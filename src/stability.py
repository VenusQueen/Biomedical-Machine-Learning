"""Compare neighborhood and clustering stability across embedding seeds."""
import argparse
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE,trustworthiness
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from embeddings import load_data,prepare,neighbor_overlap
import umap
import phate

def run(out,synthetic=False):
    X,y,source=load_data(synthetic)
    base=prepare(X)
    rows=[]; pairs=[]
    for method in ("PCA","t-SNE","UMAP","PHATE"):
        runs={}
        for seed in (42,43,44):
            estimator={
                "PCA":lambda:PCA(n_components=2,svd_solver="full"),
                "t-SNE":lambda:TSNE(n_components=2,perplexity=15,init="pca",learning_rate="auto",random_state=seed),
                "UMAP":lambda:umap.UMAP(n_neighbors=10,min_dist=.1,random_state=seed,n_jobs=1),
                "PHATE":lambda:phate.PHATE(n_components=2,knn=10,n_pca=None,random_state=seed,n_jobs=1,verbose=0)
            }[method]()
            z=estimator.fit_transform(base)
            labels=KMeans(n_clusters=2,n_init=20,random_state=42).fit_predict(z)
            runs[seed]=(z,labels)
            rows.append(dict(source=source,method=method,seed=seed,trustworthiness=trustworthiness(base,z,n_neighbors=5),ari=adjusted_rand_score(y,labels)))
        for a,b in combinations(runs,2):
            z1,l1=runs[a];z2,l2=runs[b]
            pairs.append(dict(source=source,method=method,seed_a=a,seed_b=b,neighbor_overlap=neighbor_overlap(z1,z2),cluster_ari=adjusted_rand_score(l1,l2)))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"seed_metrics.csv",index=False)
    df=pd.DataFrame(pairs)
    df.to_csv(out/"pairwise_stability.csv",index=False)
    print(df.groupby("method")[["neighbor_overlap","cluster_ari"]].mean().to_string())
    return df

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/stability")
    p.add_argument("--synthetic",action="store_true")
    a=p.parse_args();run(a.out,a.synthetic)
