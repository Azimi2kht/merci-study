"""Independent implementation based on published Algorithms 1 and 2."""
import copy
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)

class Model(nn.Module):
    def __init__(self, dim, housing=False):
        super().__init__()
        width = 100 if housing else 32
        layers = []
        for i in range(5 if housing else 2):
            layers.append(nn.Linear(dim if i == 0 else width, width))
            if housing and i == 0:
                layers.append(nn.BatchNorm1d(width))
            layers.append(nn.ReLU() if housing else nn.Tanh())
        self.features = nn.Sequential(*layers)
        self.linear = nn.Linear(width, 1)
        self.scale, self.offset, self.slope = 1., 0., 0.

    def predict(self, x, features, dropout=False):
        z = F.dropout(features, CFG["dropout"], training=dropout)
        return self.linear(z).flatten()*self.scale + self.offset + self.slope*x[:, 0]

    def forward(self, x):
        return self.predict(x, self.features(x))

def supervised(x, y, seed, epochs, housing=False):
    torch.manual_seed(seed)
    model = Model(x.shape[1], housing)
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0005 if housing else 0)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(64):
            if housing and len(i)==1:
                continue
            opt.zero_grad()
            F.mse_loss(model(x[i]), y[i]).backward()
            opt.step()
    return model.eval()

@torch.no_grad()
def sample(model, x, seed):
    torch.manual_seed(seed)
    z = model.features(x)
    return torch.stack([model.predict(x,z,True) for _ in range(CFG["draws"])], 1)

def partition(draws):
    v = draws.numpy().ravel()
    counts, grid = np.histogram(v, bins=512)
    dx = grid[1]-grid[0]
    density = gaussian_filter1d(counts.astype(float), max(.5,v.std()*len(v)**(-.2)/dx), mode="constant")
    cdf = (density.cumsum()-.5*density)/density.sum()
    centers = (grid[1:]+grid[:-1])/2
    q = cdf[density.argmax()]
    lo, hi = np.interp([q-.05,q+.05], cdf, centers)
    bins = max(2, int(np.ptp(v)/max(hi-lo,dx)))
    edges = torch.linspace(float(v.min()),float(v.max()),bins+1)
    fraction = 0 if q < .48 else 1 if q > .52 else .5
    return edges, edges[:-1]+fraction*edges.diff()

def empirical(draws, edges):
    indices = torch.bucketize(draws.contiguous(),edges[1:-1])
    counts = draws.new_zeros(len(draws),len(edges)-1)
    counts.scatter_add_(1,indices,torch.ones_like(draws))
    return counts/draws.shape[1]

def truncate(p, reps, tau):
    values, idx = p.sort(descending=True,stable=True)
    mask = (values.cumsum(1)-values < tau) if tau<1 else torch.ones_like(values,dtype=torch.bool)
    selected = torch.zeros_like(mask).scatter_(1,idx,mask)
    weights = p*selected
    return (weights@reps)/weights.sum(1),selected

def bounds(emp):
    occupied = emp>0
    k = emp.shape[1]
    lo = occupied.int().argmax(1)-int(.05*k)
    hi = k-1-occupied.flip([1]).int().argmax(1)+int(.05*k)
    return lo.clamp(min=0),hi.clamp(max=k-1)

def gaussian_prior(old, lo, hi):
    peak = old.argmax(1)
    width = torch.maximum(peak-lo,hi-peak).clamp(min=1)/CFG["kappa"]
    distance = torch.arange(old.shape[1])[None,:]-peak[:,None]
    return (-.5*(distance/width[:,None]).square()).softmax(1)

def mixture_prior(draws, reps, step):
    # Per-input two-component EM with a half-bin standard deviation floor.
    means = torch.quantile(draws,torch.tensor([.25,.75]),dim=1).T
    scales = draws.std(1,keepdim=True).expand_as(means).clamp_min(step/2)
    weights = torch.full_like(means,.5)
    for _ in range(12):
        delta = (draws[:,:,None]-means[:,None,:])/scales[:,None,:]
        r = (weights.log()[:,None,:]-scales.log()[:,None,:]-.5*delta.square()).softmax(2)
        n = r.sum(1).clamp_min(1e-8)
        weights = n/n.sum(1,keepdim=True)
        means = (r*draws[:,:,None]).sum(1)/n
        scales = ((r*(draws[:,:,None]-means[:,None,:]).square()).sum(1)/n).sqrt().clamp_min(step/2)
    z = (reps[None,:,None]-means[:,None,:])/scales[:,None,:]
    return torch.logsumexp(weights.log()[:,None,:]-scales.log()[:,None,:]-.5*z.square(),2).softmax(1)

def adapt(source, x, test, seed, method, cfg, record=False):
    """Only unlabeled features enter. Test predictions never enter a training loss."""
    model = copy.deepcopy(source)
    draws = sample(source,x,seed+100)
    test_draws = sample(source,test,seed+101)
    edges,reps = partition(draws)
    old = empirical(draws,edges)
    test_old = empirical(test_draws,edges)
    lo,hi = bounds(old)
    axis = torch.arange(len(reps))
    partial = ((axis>=lo[:,None]) & (axis<=hi[:,None])).float()
    partial /= partial.sum(1,keepdim=True)
    torch.manual_seed(seed+200)
    head = nn.Sequential(nn.Linear(model.linear.in_features,cfg["head_width"]),nn.ReLU(),
                         nn.Linear(cfg["head_width"],len(reps)))
    log_weights = nn.Parameter(torch.zeros(3))
    opt = torch.optim.Adam([{"params":model.features.parameters(),"lr":.0005},
                            {"params":model.linear.parameters()}, {"params":head.parameters()},
                            {"params":[log_weights]}],lr=.005)
    tau = 1 if method=="full_mean" else CFG["tau"]
    fixed = source(x).detach() if method=="deterministic" else draws.mean(1)
    mix = mixture_prior(draws,reps,float(edges[1]-edges[0])) if method=="mixture" else None
    history = []
    def snapshot(epoch):
        with torch.no_grad():
            pseudo,mask = truncate(test_old,reps,tau)
            return dict(epoch=epoch,pred=model(test).numpy(),pseudo=pseudo.numpy(),
                        hist=test_old.numpy(),mask=mask.numpy())
    history.append(snapshot(0))
    if method=="source":
        return edges.numpy(),reps.numpy(),test_draws.numpy(),history
    self_train = method in ("deterministic","mc_mean")
    for epoch in range(1,cfg["epochs"]+1):
        with torch.no_grad():
            log_weights.zero_()
        warm = epoch<=cfg["warm"]
        pseudo = truncate(old,reps,tau)[0]
        prior = mix if mix is not None else gaussian_prior(old,lo,hi)
        for i in torch.randperm(len(x)).split(64):
            z = model.features(x[i])
            pred = model.predict(x[i],z)
            if self_train:
                if warm:
                    continue
                loss = F.mse_loss(pred,fixed[i])
            else:
                frozen = warm or method=="frozen_features"
                logp = head(z.detach() if frozen else z).log_softmax(1)
                w = log_weights.clamp(-10,10).exp()
                loss = logp.sum()*0
                if method!="no_partial":
                    loss = loss-w[0]*(partial[i]*logp).sum(1).mean()-.5*log_weights[0]
                if method!="no_prior":
                    loss = loss+w[1]*F.kl_div(logp,prior[i],reduction="batchmean")-.5*log_weights[1]
                if not warm:
                    pred = model.predict(x[i],z.detach()) if frozen else pred
                    mse = F.mse_loss(pred,pseudo[i])
                    reg = (mse+1e-10).sqrt()+.0005*torch.cat([model.linear.weight.ravel(),model.linear.bias]).norm() if method=="MERCI-R" else mse
                    loss = loss+w[2]*reg-.5*log_weights[2]
            opt.zero_grad()
            loss.backward()
            opt.step()
        if not self_train:
            with torch.no_grad():
                a = CFG["alpha"]
                old = a*old+(1-a)*head(model.features(x)).softmax(1)
                test_old = a*test_old+(1-a)*head(model.features(test)).softmax(1)
        if record or epoch==cfg["epochs"]:
            history.append(snapshot(epoch))
    return edges.numpy(),reps.numpy(),test_draws.numpy(),history
