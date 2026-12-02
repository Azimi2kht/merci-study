from method import *
import pandas as pd
from hashlib import sha256

def scores(pred,y):
    err = pred-y
    return dict(mae=np.abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),
                r2=1-np.mean(err**2)/np.var(y),signed=err.mean())

if __name__=="__main__":
    path = ROOT/"data/housing.csv"
    print("Data SHA256",sha256(path.read_bytes()).hexdigest(),flush=True)
    df = pd.read_csv(path).dropna()
    near = df.pop("ocean_proximity")=="NEAR BAY"
    z = (df-df[~near].mean())/(df[~near].std(ddof=0)+1e-8)
    y = tensor(z.pop("median_house_value"))
    x = tensor(z)
    near = near.to_numpy()
    cfg = CFG["benchmark"]
    rows = []
    for seed in CFG["seeds"]:
        perm = np.random.default_rng(seed).permutation(np.flatnonzero(~near))
        i = perm[:int(.9*len(perm))]
        m = supervised(x[i],y[i],seed,cfg["source_epochs"],True)
        for method in ["source","MERCI","MERCI-R"]:
            _,_,_,history = adapt(m,x[near],x[near],seed,method,cfg)
            rows.append(dict(seed=seed,method=method,**scores(history[-1]["pred"],y[near].numpy())))
        pd.DataFrame(rows).to_csv(ROOT/"results/benchmark.csv",index=False)
        print(rows[-3:],flush=True)
