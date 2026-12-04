"""Compare unsupervised embeddings on Golub leukemia expression data."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml, make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

SEED = 42

def load_data(synthetic=False):
    if synthetic:
        X,y = make_blobs(n_samples=72,n_features=40,centers=2,random_state=SEED)
        return X,y.astype(str),"synthetic smoke test"
    data = fetch_openml(data_id=1104,as_frame=True,parser="auto")
    X = data.data.to_numpy(dtype=float)
    y = np.asarray(data.target).astype(str)
    if X.shape != (72,7129) or len(np.unique(y)) != 2:
        raise ValueError(f"Unexpected OpenML dataset shape or labels: {X.shape}")
    return X,y,"OpenML 1104: Golub leukemia"

def prepare(X):
    if not np.isfinite(X).all():
        raise ValueError("Expression matrix contains nonfinite values")
    X = VarianceThreshold().fit_transform(X)
    X = StandardScaler().fit_transform(X)
    return PCA(n_components=min(30,X.shape[0]-1,X.shape[1]),random_state=SEED,svd_solver="full").fit_transform(X)

def neighbor_overlap(X,Z,k=5):
    def neighbors(A):
        return NearestNeighbors(n_neighbors=k).fit(A).kneighbors(return_distance=False)
    a,b = neighbors(X),neighbors(Z)
    return float(np.mean([len(set(i)&set(j))/k for i,j in zip(a,b)]))

def run(out,synthetic=False):
    import umap
    import phate
    X,y,source = load_data(synthetic)
    base = prepare(X)
    estimators = {
        "PCA": PCA(n_components=2,svd_solver="full"),
        "t-SNE": TSNE(n_components=2,perplexity=15,init="pca",learning_rate="auto",random_state=SEED),
        "UMAP": umap.UMAP(n_neighbors=10,min_dist=.1,random_state=SEED,n_jobs=1),
        "PHATE": phate.PHATE(n_components=2,knn=10,n_pca=None,random_state=SEED,n_jobs=1,verbose=0)
    }
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    fig,axes = plt.subplots(2,2,figsize=(10,9))
    for (name,est),ax in zip(estimators.items(),axes.ravel()):
        t = time.perf_counter()
        Z = est.fit_transform(base)
        elapsed = time.perf_counter()-t
        if Z.shape != (len(y),2) or not np.isfinite(Z).all():
            raise ValueError(f"Invalid embedding: {name}")
        # Fixed two-cluster comparison, based on known dataset design, not labels per sample.
        cluster = KMeans(n_clusters=2,n_init=20,random_state=SEED).fit_predict(Z)
        rows.append(dict(method=name,trustworthiness=trustworthiness(base,Z,n_neighbors=5),
                         neighbor_overlap=neighbor_overlap(base,Z),
                         silhouette=silhouette_score(Z,cluster),
                         ari=adjusted_rand_score(y,cluster),
                         nmi=normalized_mutual_info_score(y,cluster),
                         embedding_seconds=elapsed))
        for label in np.unique(y):
            mask=y==label
            ax.scatter(Z[mask,0],Z[mask,1],label=label,alpha=.8)
        ax.set_title(name)
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.legend(fontsize=8)
        pd.DataFrame(dict(dim1=Z[:,0],dim2=Z[:,1],label=y,cluster=cluster)).to_csv(out/f"{name.lower()}.csv",index=False)
    fig.suptitle(source+" | labels used only for evaluation")
    fig.tight_layout()
    fig.savefig(out/"embeddings.png",dpi=160)
    plt.close(fig)
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/"embedding_metrics.csv",index=False)
    (out/"metadata.json").write_text(json.dumps(dict(source=source,seed=SEED,samples=len(y),features=X.shape[1],preliminary_pcs=base.shape[1],neighbors=5),indent=2)+"\n")
    print(metrics.to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/embeddings")
    p.add_argument("--synthetic",action="store_true")
    a=p.parse_args()
    run(a.out,a.synthetic)
