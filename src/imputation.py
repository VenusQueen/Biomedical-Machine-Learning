"""Controlled synthetic count masking experiment, not biological validation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import magic

def simulate(seed):
    rng=np.random.default_rng(seed)
    groups=np.repeat(np.arange(3),60)
    rates=rng.gamma(2,2,(3,60))+.2
    counts=rng.poisson(rates[groups])
    truth=np.log1p(counts)
    mask=(counts>0)&(rng.random(counts.shape)<.2)
    observed=truth.copy()
    observed[mask]=0
    return truth,observed,mask,groups

def run(out):
    rows=[]
    for seed in (42,43,44):
        truth,x,mask,groups=simulate(seed)
        mean=np.broadcast_to(x.mean(axis=0),x.shape)
        recovered=np.asarray(magic.MAGIC(knn=5,t=3,n_pca=20,random_state=seed,verbose=0).fit_transform(x))
        for name,pred in (("zero",x),("gene_mean",mean),("MAGIC",recovered)):
            rows.append(dict(seed=seed,method=name,masked_rmse=np.sqrt(np.mean((pred[mask]-truth[mask])**2)),observed_rmse=np.sqrt(np.mean((pred[~mask]-truth[~mask])**2))))
    df=pd.DataFrame(rows)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/"imputation_metrics.csv",index=False)
    print(df.to_string(index=False))
    return df

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/imputation")
    run(p.parse_args().out)
