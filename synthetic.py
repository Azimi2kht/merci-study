import copy
from itertools import product
import numpy as np
import pandas as pd
from method import CFG, ROOT, supervised, tensor, adapt
from evaluate import scores, distribution

P=CFG["pilot"]
METHODS=["source","deterministic","mc_mean","MERCI","MERCI-R","no_prior","no_partial",
         "full_mean","mixture","frozen_features"]
def f(u):
    return 1+.8*u+.35*np.sin(np.pi*u)

# Population SD under the unimodal control, computed from the fixed generator.
signal_variance=.8**2/3+.35**2/2+2*.8*.35/np.pi
label_sd=np.sqrt(signal_variance+.12**2)
signal_rms=np.sqrt(signal_variance+1)

def condition(name,kind="none",level=0,trained=False,gap=0,w=.5,sd=.12,shift=.4):
    return dict(case=name,kind=kind,level=level,trained=trained,gap=gap,w=w,sd=sd,shift=shift)

def design():
    yield condition("control")
    for kind,level in product(["add","multiply","input"],P["bias_levels"]):
        yield condition(f"{kind}_{level}",kind,level)
    for kind,level in product(["add","multiply","input"],[-1,1]):
        yield condition(f"trained_{kind}_{level}",kind,level,True)
    # One-factor sweeps about the separated, balanced reference.
    settings={(g,.5,.12,.4) for g in P["separations"] if g}
    settings.update((2,w,.12,.4) for w in P["weights"])
    settings.update((2,.5,s,.4) for s in P["sigmas"])
    settings.update((2,.5,.12,s) for s in P["shifts"])
    for g,w,s,shift in sorted(settings):
        yield condition(f"mix_{g:g}_{w:g}_{s:g}_{shift:g}",gap=g,w=w,sd=s,shift=shift)

def perturb(kind,level):
    d=level*label_sd
    return (1+d/signal_rms if kind=="multiply" else 1,
            d if kind=="add" else 0, np.sqrt(3)*d if kind=="input" else 0)

def run(seed):
    rng=np.random.default_rng(seed)
    us,ua,ut=[rng.uniform(-1,1,P[n]) for n in ("n_source","n_adapt","n_test")]
    source_y=f(us)+rng.normal(0,.12,len(us))
    noise_a,noise_t=[rng.normal(size=len(u)) for u in (ua,ut)]
    coin_a,coin_t=[rng.random(len(u)) for u in (ua,ut)]
    def X(u,shift=0):
        return tensor((u+shift)[:,None])
    base=supervised(X(us),tensor(source_y),seed,P["source_epochs"])
    rows,stages,examples=[],[],[]
    cache={}
    for c in design():
        kind,level,trained,gap,w,sd,shift=[c[k] for k in ("kind","level","trained","gap","w","sd","shift")]
        scale,offset,slope=perturb(kind,level)
        if trained:
            m=supervised(X(us),tensor(scale*source_y+offset+slope*us),seed,P["source_epochs"])
        else:
            m=copy.deepcopy(base)
            m.scale,m.offset,m.slope=scale,offset-slope*shift,slope
        xa,xt=X(ua,shift),X(ut,shift)
        # Reuse identical label-blind fits across target laws with the same observations.
        key=kind,level,trained,shift
        if key not in cache:
            cache[key]={method:adapt(m,xa,xt,seed,method,P,record=method=="MERCI") for method in METHODS}
        fits=cache[key]
        y=f(ut)+np.where(coin_t<w,-gap/2,gap/2)+sd*noise_t
        truth=f(ut)+(.5-w)*gap
        oracle_y=f(ua)+np.where(coin_a<w,-gap/2,gap/2)+sd*noise_a
        oracle=supervised(xa,tensor(oracle_y),seed,P["source_epochs"])
        base_rmse=scores(fits["source"][3][0]["pred"],y)["rmse"]
        def append(method,pred,extra):
            score=scores(pred,y)
            rows.append(dict(**c,seed=seed,method=method,**score,**extra,
                             mean_rmse=np.mean((pred-truth)**2)**.5,
                             improvement=1-score["rmse"]/base_rmse,
                             negative=float(score["rmse"]>base_rmse+1e-8)))
        append("oracle",oracle(xt).detach().numpy(),{})
        for method,(e,r,draws,hist) in fits.items():
            state=hist[-1]
            extra={}
            if method not in ("deterministic","mc_mean"):
                extra,mass=distribution(e,state["hist"],state["mask"],y,f(ut),gap,w,sd)
                extra["pseudo_mean_rmse"]=np.mean((state["pseudo"]-truth)**2)**.5
                if gap>0:
                    extra["pseudo_in_gap"]=np.mean(abs(state["pseudo"]-f(ut))<gap/4)
            append(method,state["pred"],extra)
            if method=="MERCI":
                for h in hist:
                    stages.append(dict(case=c["case"],seed=seed,epoch=h["epoch"],
                        source_mc=(draws.mean(1)-truth).mean(),
                        histogram=(h["hist"]@r-truth).mean(),pseudo=(h["pseudo"]-truth).mean(),
                        prediction=(h["pred"]-truth).mean(),rmse=scores(h["pred"],y)["rmse"],
                        slope_error=np.mean((h["pred"]-truth)*ut)/np.mean(ut**2)))
                if seed==CFG["seeds"][0]:
                    for i in [int(np.abs(ut-v).argmin()) for v in [-.7,0,.7]]:
                        for k in range(len(r)):
                            examples.append(dict(case=c["case"],index=i,x=float(xt[i,0]),mean=truth[i],
                                low=e[k],high=e[k+1],true_mass=mass[i,k],mc=hist[0]["hist"][i,k],
                                final=state["hist"][i,k],selected=state["mask"][i,k],pseudo=state["pseudo"][i],
                                prediction=state["pred"][i]))
    for name,data in [("scores",rows),("stages",stages),("examples",examples)]:
        if data:
            pd.DataFrame(data).to_csv(ROOT/f"results/{name}_{seed}.csv",index=False)
    print("Completed synthetic seed",seed,len(rows),flush=True)

if __name__=="__main__":
    for seed in CFG["seeds"]:
        run(seed)
