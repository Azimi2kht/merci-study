"""Final evaluation on independent outcomes and known conditional laws."""
import numpy as np
from scipy.special import ndtr, rel_entr
from scipy.signal import find_peaks
from benchmark import scores

def cdf(grid, mu, gap, w, sd):
    return w*ndtr((grid-mu+gap/2)/sd)+(1-w)*ndtr((grid-mu-gap/2)/sd)

def peaks(p):
    # Include boundary maxima. Require 5% prominence relative to tallest peak.
    return find_peaks(np.r_[0,p,0],prominence=.05*p.max())[0]-1

def distribution(edges, p, mask, y, mu, gap, w, sd):
    width = edges[1]-edges[0]
    mid = (edges[1:]+edges[:-1])/2
    exact = cdf(edges,mu[:,None],gap,w,sd)
    mass = np.diff(exact,axis=1)
    true = np.column_stack([exact[:,0],mass,1-exact[:,-1]])
    pred = np.pad(p.astype(float),((0,0),(1,1)))
    avg = (pred+true)/2
    js = .5*(rel_entr(pred,avg)+rel_entr(true,avg)).sum(1)
    # Continuous histogram is uniform within each bin. Quadrature includes +/- 9 noise SD.
    grid = np.linspace(min(edges[0],mu.min()-gap/2-9*sd,y.min()),
                       max(edges[-1],mu.max()+gap/2+9*sd,y.max()),1025)
    b = np.searchsorted(edges,grid,side="right")-1
    idx = np.clip(b,0,len(mid)-1)
    prefix = np.column_stack([np.zeros(len(p)),np.cumsum(p,axis=1)])
    F = prefix[:,idx]+p[:,idx]*np.clip((grid-edges[idx])/width,0,1)
    F[:,b<0]=0
    F[:,b>=len(mid)]=1
    exact_cdf = cdf(grid,mu[:,None],gap,w,sd)
    obsbin = np.searchsorted(edges,y,side="right")-1
    inside = (obsbin>=0)&(obsbin<len(mid))
    col = obsbin.clip(0,len(mid)-1)
    rows = np.arange(len(y))
    density = np.where(inside,p[rows,col]/width,0)
    # Fixed heavy-tailed contamination for separately reported finite continuous log score.
    center=(edges[0]+edges[-1])/2
    scale=edges[-1]-edges[0]
    robust_density=.999*density+.001/(np.pi*scale*(1+((y-center)/scale)**2))
    correct, secondary, lost = [],[],[]
    local = np.linspace(-gap/2-8*sd,gap/2+8*sd,1001)
    shape=w*np.exp(-.5*((local+gap/2)/sd)**2)+(1-w)*np.exp(-.5*((local-gap/2)/sd)**2)
    offsets=local[peaks(shape)]
    for i,prob in enumerate(p):
        loc=mid[peaks(prob)]
        targets=mu[i]+offsets
        ok=len(loc)==len(targets) and np.all(abs(loc-targets)<=max(width,sd))
        correct.append(ok)
        if len(targets)==2:
            weak=targets[0 if w<=.5 else 1]
            k=np.searchsorted(edges,weak)-1
            secondary.append(0<=k<len(mid) and mask[i,k])
            lost.append(any(abs(loc-weak)<=max(width,sd)))
    covs=[]
    order=np.argsort(-p,axis=1,kind="stable")
    sorted_p=np.take_along_axis(p,order,axis=1)
    for level in (.25,.5,.68,.8,.95):
        selected=np.take_along_axis(sorted_p.cumsum(1)-sorted_p<level,np.argsort(order,axis=1),axis=1)
        covs.append(((p*selected).sum(1).mean(),(selected[rows,col]&inside).mean()))
    return dict(js=js.mean(),wasserstein=np.trapezoid(abs(F-exact_cdf),grid,axis=1).mean(),
                crps=np.trapezoid((F-(grid>=y[:,None]))**2,grid,axis=1).mean(),
                nll=float("inf") if np.any(density<=0) else -np.log(density).mean(),
                nll_contaminated=-np.log(robust_density).mean(),zero_density=(density<=0).mean(),
                coverage=(mask[rows,col]&inside).mean(),true_selected_mass=(mass*mask).sum(1).mean(),
                calibration=np.mean([abs(a-b) for a,b in covs]),mode_accuracy=np.mean(correct),
                weak_mode_kept=np.mean(secondary) if secondary else np.nan,
                weak_mode_detected=np.mean(lost) if lost else np.nan,
                true_mode_count=len(offsets),outside_mass=(true[:,0]+true[:,-1]).mean(),
                **{f'{name}_{level}':pair[j] for pair,level in zip(covs,[25,50,68,80,95])
                   for j,name in enumerate(['mass','covered'])}),mass
