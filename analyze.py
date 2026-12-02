"""Rebuild paired summaries, vector figures and offline interactive HTML."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t, binomtest
from method import CFG, ROOT

R=ROOT/"results"
F=ROOT/"figures"
def read(name):
    return pd.concat([pd.read_csv(x) for x in sorted(R.glob(name+"_*.csv"))],ignore_index=True)
d=read("scores")
st=read("stages")
ex=read("examples")
b=pd.read_csv(R/"benchmark.csv")
assert len(b)==15 and len(d)==27*11*5 and not d.duplicated(["seed","method","case"]).any()
assert set(d.seed)==set(CFG["seeds"]) and np.isfinite(d.rmse).all()
def summarize(frame,groups,metrics,file):
    rec=[]
    for keys,g in frame.groupby(groups):
        for metric in metrics:
            x=g[metric].dropna().to_numpy()
            if not len(x):
                continue
            sd=np.std(x,ddof=1) if len(x)>1 and np.isfinite(x).all() else np.nan
            avg=x.mean()
            hw=t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x)) if np.isfinite(sd) else np.nan
            low,high=avg-hw,avg+hw
            if metric=="negative":
                low,high=binomtest(int(x.sum()),len(x)).proportion_ci(method="wilson")
            rec.append({**dict(zip(groups,keys if isinstance(keys,tuple) else (keys,))),"metric":metric,
                        "n":len(x),"mean":avg,"sd":sd,"lo95":low,"hi95":high})
    pd.DataFrame(rec).to_csv(R/file,index=False)
summarize(d,["case","method"],d.columns[d.columns.get_loc("mae"):],"summary.csv")
summarize(b,["method"],["mae","rmse","r2","signed"],"benchmark_summary.csv")
pairs=[]
for (case,seed),g in d.groupby(["case","seed"]):
    g=g.set_index("method")
    for ref in ["source","MERCI"]:
        for method,row in g.iterrows():
            pairs.append(dict(case=case,seed=seed,method=method,reference=ref,
                **{k:row[k]-g.loc[ref,k] for k in ["rmse","mean_rmse","signed","wasserstein","js","crps","mode_accuracy","weak_mode_kept"]}))
paired=pd.DataFrame(pairs)
summarize(paired,["case","method","reference"],paired.columns[4:],"paired.csv")
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "svg.fonttype":"none","pdf.fonttype":42,"figure.dpi":140})
colors=["#194d64","#bc491e","#138279","#794275","#676a76"]
def finish(fig,name):
    fig.tight_layout()
    for ext in ["svg","pdf"]:
        fig.savefig(F/(name+"."+ext),bbox_inches="tight")
    plt.close(fig)
def line(ax,g,x,y,label,color):
    s=g.groupby(x)[y].agg(["mean","std","count"]).sort_index()
    v=s["mean"].to_numpy()
    half=2.776*s["std"].to_numpy()/np.sqrt(s["count"].to_numpy())
    xx=s.index.to_numpy()
    ax.plot(xx,v,"o-",ms=3,color=color,label=label)
    ax.fill_between(xx,v-half,v+half,color=color,alpha=.12)
def legend(ax):
    ax.legend(frameon=False,fontsize=8)
fig,axes=plt.subplots(2,3,figsize=(10,5.7),sharex=True,sharey="row")
for j,kind in enumerate(["add","multiply","input"]):
    for method,col in zip(["source","MERCI"],colors):
        sub=d[(d.method==method)&(~d.trained)&((d.kind==kind)|(d.case=="control"))]
        line(axes[0,j],sub,"level","rmse",method,col)
        line(axes[1,j],sub,"level","signed",method,col)
    axes[0,j].set_title(kind.capitalize())
    axes[1,j].axhline(0,color="grey",lw=.6)
    axes[1,j].set_xlabel("Signed perturbation (target SD)")
axes[0,0].set_ylabel("Test RMSE")
axes[1,0].set_ylabel("Mean signed test error")
legend(axes[0,0])
finish(fig,"bias")
fig,ax=plt.subplots(figsize=(5.8,4))
for j,kind in enumerate(["add","multiply","input"]):
    pivot=d[(d.kind==kind)&(~d.trained)].pivot(index=["level","seed"],columns="method",values="signed")
    means=pivot.groupby(level=0).mean()
    ax.plot(means.source,means.MERCI,"o-",label=kind,color=colors[j])
ax.axline((0,0),slope=1,color="grey",ls="--",lw=.8)
ax.set(xlabel="Initial mean signed error",ylabel="Final mean signed error")
legend(ax)
finish(fig,"residual")
fig,axes=plt.subplots(1,2,figsize=(8,3.8),sharey=True)
for ax,case in zip(axes,["add_-1","add_1"]):
    for name,color in zip(["source_mc","histogram","pseudo","prediction"],colors):
        line(ax,st[st.case==case],"epoch",name,name.replace("_"," "),color)
    ax.set(title=case.replace("_"," "),xlabel="Adaptation epoch")
axes[0].set_ylabel("Signed error against conditional mean")
legend(axes[0])
finish(fig,"trajectories")
fig,axes=plt.subplots(1,3,figsize=(10,3.5))
s=d[(d.kind=="none")&(d.w==.5)&(d.sd==.12)&(d["shift"]==.4)]
for ax,metric,title in zip(axes,["mean_rmse","wasserstein","mode_accuracy"],["Conditional mean RMSE","Wasserstein distance","Mode recovery fraction"]):
    for method,col in zip(["source","MERCI","no_prior","mixture"],colors):
        line(ax,s[s.method==method],"gap",metric,method,col)
    ax.set(xlabel="Mode separation",ylabel=title)
legend(axes[0])
finish(fig,"separation")
case="mix_2_0.5_0.12_0.4"
g=d[d.case==case]
fig,axes=plt.subplots(1,2,figsize=(8,3.8))
for method,color in zip(["source","MERCI","no_prior","mixture"],colors):
    group=g[g.method==method]
    v=[25,50,68,80,95]
    x=[group[f"mass_{k}"].mean() for k in v]
    y=[group[f"covered_{k}"].mean() for k in v]
    axes[0].plot(x,y,"o-",ms=3,label=method,color=color)
    axes[1].plot(v,y,"o-",ms=3,label=method,color=color)
axes[0].axline((0,0),slope=1,ls="--",color="grey")
axes[0].set(xlabel="Selected probability mass",ylabel="Observed coverage",xlim=(0,1.02),ylim=(0,1.02))
axes[1].set(xlabel="Requested mass (%)",ylabel="Observed coverage",ylim=(0,1.02))
legend(axes[0])
finish(fig,"calibration")
fig,axes=plt.subplots(1,2,figsize=(8,4),sharey=True)
methods=["source","deterministic","mc_mean","MERCI","MERCI-R","no_prior","no_partial","full_mean","mixture","frozen_features","oracle"]
for ax,metric in zip(axes,["mean_rmse","wasserstein"]):
    v=g.groupby("method")[metric].agg(["mean","std"]).reindex(methods)
    ax.errorbar(v["mean"],np.arange(len(v)),xerr=v["std"]*2.776/np.sqrt(5),fmt="o",color=colors[0],capsize=2)
    ax.set(xlabel={"mean_rmse":"Conditional mean RMSE","wasserstein":"Wasserstein distance"}[metric])
axes[0].set_yticks(range(len(methods)),methods)
axes[0].invert_yaxis()
finish(fig,"ablation")
# Emit every case on a shared x/y scale. Each probability is divided by its bin width.
groups={}
for (name,i),g in ex.groupby(["case","index"]):
    g=g.sort_values("low")
    groups.setdefault(name,[]).append(dict(x=float(g.x.iloc[0]),edges=[*g.low,float(g.high.iloc[-1])],
        truth=g.true_mass.tolist(),mc=g.mc.tolist(),final=g.final.tolist(),
        keep=g.selected.astype(int).tolist(),pseudo=float(g.pseudo.iloc[0]),mean=float(g["mean"].iloc[0])))
for series in groups.values():
    series.sort(key=lambda z:z["x"])
fig,axes=plt.subplots(1,2,figsize=(8,3.6),sharex=True,sharey=True)
for ax,name in zip(axes,["control",case]):
    h=groups[name][1]
    for key,color in zip(["truth","mc","final"],colors):
        ax.stairs(np.array(h[key])/np.diff(h["edges"]),h["edges"],label=key,color=color)
    ax.axvline(h["pseudo"],ls="--",color=colors[3],label="pseudo-label")
    ax.set(xlabel="Response",title=name.split("_")[0].capitalize())
axes[0].set_ylabel("Bin-average density")
legend(axes[0])
finish(fig,"distributions")
fig,axes=plt.subplots(1,2,figsize=(8,3.8),sharex=True,sharey=True)
for ax,name,title in zip(axes,["input_-1","add_-1"],["Input-dependent bias (−1 SD)","Additive bias (−1 SD)"]):
    pivot=d[d.case==name].pivot(index="seed",columns="method",values="rmse")
    for seed,row in pivot.iterrows():
        ax.plot([0,1],[row.source,row.MERCI],"o-",ms=4,color=colors[0],alpha=.75)
    ax.set_xticks([0,1],["Source","MERCI"])
    ax.set(xlim=(-.2,1.2),title=title)
axes[0].set_ylabel("Test RMSE, one line per seed")
finish(fig,"cases")
baseline=st[st.case=="control"].set_index(["seed","epoch"])
injected=[]
for case,group in st[st.case.str.startswith("add_")].groupby("case"):
    excess=group.set_index(["seed","epoch"]).prediction-baseline.prediction
    for seed,values in excess.groupby(level="seed"):
        v=values.droplevel("seed")
        injected.append(dict(case=case,seed=seed,initial=v.loc[0],final=v.loc[12],retained=v.loc[12]/v.loc[0]))
pd.DataFrame(injected).to_csv(R/"injected_offset.csv",index=False)
titles={"cases":"A consistent improvement and a consistent failure","bias":"Error by source perturbation","residual":"Residual versus initial bias",
        "trajectories":"Bias during adaptation","separation":"Accuracy by mode separation",
        "calibration":"Selected bins and coverage","ablation":"Method comparison","distributions":"Distributions at fixed inputs"}
# Inline SVG and data keep the page usable offline.
cards="".join(f'<section><h2>{title}</h2>{"<svg"+(F/(key+".svg")).read_text().split("<svg",1)[1]}<p><a href="figures/{key}.pdf">Vector PDF</a></p></section>' for key,title in titles.items())
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MERCI study</title>
<style>body{margin:0 auto;padding:24px;max-width:1000px;color:#14323e;font:16px/1.5 system-ui;background:#f7f8f6}section{background:white;padding:20px;margin:18px 0;border:1px solid #d5dad6}h1{font-size:clamp(28px,5vw,54px);line-height:1.04}svg{width:100%;height:auto}select{font:inherit;margin:4px}a{color:#145575}#legend{font-size:.92em}</style>
<h1>MERCI under source bias and hidden target modes</h1><p>Five paired CPU seeds. Paper-based reimplementation. Shaded bands and error bars show pointwise 95% Student t intervals across seeds.</p><p><a href="REPORT.md">Research report</a> · <a href="results/summary.csv">Summary data</a> · <a href="results/paired.csv">Paired differences</a></p>
<section><h2>Inspect one target input</h2><label>Condition <select id="case"></select></label><label>Input <select id="idx"></select></label>
<p id="legend">Blue = true bin density · Orange = initial dropout · Green = final histogram · Dashed = pseudo-label · Dotted = conditional mean. Grey bars mark retained bins.</p>
<svg id="plot" viewBox="0 0 760 310" role="img" aria-label="Conditional density by response"></svg><p id="caption"></p></section>"""
script="""
const D=DATA, sel=document.getElementById('case'), idx=document.getElementById('idx'), plot=document.getElementById('plot');
for(const k of Object.keys(D))sel.add(new Option(k,k));
sel.value='mix_2_0.5_0.12_0.4';
const all=Object.values(D).flat(), low=Math.floor(Math.min(...all.map(d=>d.edges[0]))),high=Math.ceil(Math.max(...all.map(d=>d.edges.at(-1))));
const ymax=Math.ceil(Math.max(...all.map(d=>Math.max(...d.truth,...d.mc,...d.final)/(d.edges[1]-d.edges[0]))));
function draw(){const d=D[sel.value][+idx.value],x=v=>45+(v-low)*680/(high-low),y=v=>255-v*225/ymax;
let out='<path d="M45 30V255H725" fill="none" stroke="#647079"/>';
for(let k=low;k<=high;k++)out+='<text x="'+x(k)+'" y="278" text-anchor="middle">'+k+'</text>';
for(let k=0;k<=ymax;k+=Math.max(1,Math.ceil(ymax/5)))out+='<text x="35" y="'+y(k)+'" text-anchor="end">'+k+'</text>';
for(let j=0;j<d.keep.length;j++)if(d.keep[j])out+='<rect x="'+x(d.edges[j])+'" y="251" width="'+(x(d.edges[j+1])-x(d.edges[j]))+'" height="4" fill="#777"/>';
for(const [key,c] of [['truth','#194d64'],['mc','#bc491e'],['final','#138279']]){
let points=[];d[key].forEach((v,j)=>{let h=y(v/(d.edges[j+1]-d.edges[j]));points.push(x(d.edges[j])+','+h,x(d.edges[j+1])+','+h)});out+='<polyline fill="none" stroke="'+c+'" stroke-width="2.5" points="'+points.join(' ')+'"/>'}
for(const [key,dash] of [['pseudo','8 3'],['mean','2 3']])out+='<path d="M'+x(d[key])+' 30V250" stroke="#503957" stroke-dasharray="'+dash+'"/>';
plot.innerHTML=out+'<text x="555" y="300">Response</text><text x="46" y="18">Bin-average density</text>';
document.getElementById('caption').textContent='Seed 11. Input '+d.x.toFixed(3)+'. Conditional mean '+d.mean.toFixed(3)+'. Refined pseudo-label '+d.pseudo.toFixed(3)+'.';}
function options(){idx.innerHTML='';D[sel.value].forEach((d,i)=>idx.add(new Option(d.x.toFixed(3),i)));idx.value='1';draw()}
sel.onchange=options;idx.onchange=draw;options();
"""
(ROOT/"index.html").write_text(html+cards+"<script>"+script.replace("DATA",json.dumps(groups,separators=(",",":")))+"</script></html>")
