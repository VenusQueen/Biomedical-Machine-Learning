"""Portable adaptation of the recovered gene-expression clustering exercise."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,dendrogram
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score,adjusted_rand_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run(path,out):
    genes=pd.read_csv(path,header=None).to_numpy(dtype=float)
    if genes.shape!=(1000,40) or not np.isfinite(genes).all():
        raise ValueError("Expected finite 1000-gene by 40-sample Ch12Ex13 matrix")
    samples=genes.T
    if np.any(np.std(samples,axis=1)==0):
        raise ValueError("Correlation distance undefined for a constant sample")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    dist=pdist(samples,metric="correlation")
    for method in ("single","complete","average"):
        fig,ax=plt.subplots(figsize=(12,5))
        dendrogram(linkage(dist,method=method),ax=ax,labels=[str(i+1) for i in range(40)])
        ax.set_title(method+" linkage, correlation distance")
        fig.tight_layout();fig.savefig(out/f"{method}.png");plt.close(fig)
    z=PCA(n_components=2,svd_solver="full").fit_transform(StandardScaler().fit_transform(samples))
    labels=KMeans(n_clusters=2,n_init=20,random_state=0).fit_predict(z)
    # Stated ordering from the textbook exercise; verify against input provenance.
    reference=np.repeat([0,1],20)
    result=dict(silhouette=silhouette_score(z,labels),ari_assuming_stated_order=adjusted_rand_score(reference,labels))
    pd.DataFrame([result]).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(dict(sample=np.arange(1,41),pc1=z[:,0],pc2=z[:,1],cluster=labels)).to_csv(out/"coordinates.csv",index=False)
    print(result)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input");p.add_argument("--out",default="results/course_clustering")
    a=p.parse_args();run(a.input,a.out)
