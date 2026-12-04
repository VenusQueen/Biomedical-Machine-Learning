"""Educational benchmark on the public Wisconsin Diagnostic Breast Cancer dataset."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, roc_auc_score,
                             average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

def load_data():
    data = load_breast_cancer(as_frame=True)
    # sklearn encodes malignant as 0; explicitly make malignancy positive.
    return data.data, (data.target == 0).astype(int)

def models():
    return {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)
    }

def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25,
                                         stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    fig, ax = plt.subplots(figsize=(7,5))
    fig2, axes = plt.subplots(1,3,figsize=(12,4))
    for (name, model), cm_ax in zip(models().items(), axes):
        scores = cross_validate(model, Xtr, ytr, cv=cv,
                                scoring=["roc_auc","balanced_accuracy"],
                                error_score="raise")
        model.fit(Xtr,ytr)
        prob = model.predict_proba(Xte)[:,1]
        pred = model.predict(Xte)
        rows.append({"model":name,
                     "cv_auc_mean":float(scores["test_roc_auc"].mean()),
                     "cv_auc_sd":float(scores["test_roc_auc"].std(ddof=1)),
                     "cv_balanced_accuracy_mean":float(scores["test_balanced_accuracy"].mean()),
                     "test_auc":roc_auc_score(yte,prob),
                     "test_average_precision":average_precision_score(yte,prob),
                     "test_balanced_accuracy":balanced_accuracy_score(yte,pred)})
        RocCurveDisplay.from_predictions(yte,prob,name=name,ax=ax)
        ConfusionMatrixDisplay(confusion_matrix(yte,pred,labels=[0,1]),
                               display_labels=["benign","malignant"]).plot(ax=cm_ax,colorbar=False)
        cm_ax.set_title(name)
        if name == "logistic":
            pd.DataFrame({"feature":X.columns,"standardized_coefficient":model[-1].coef_[0]}).to_csv(out/"logistic_coefficients.csv",index=False)
    ax.set_title("Held-out ROC curves")
    fig.tight_layout()
    fig.savefig(out/"roc.png",dpi=160)
    plt.close(fig)
    fig2.tight_layout()
    fig2.savefig(out/"confusion_matrices.png",dpi=160)
    plt.close(fig2)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    pca = make_pipeline(StandardScaler(),PCA(n_components=2))
    pca.fit(Xtr)
    coords = pca.transform(Xte)
    fig, ax = plt.subplots(figsize=(7,5))
    for label, name in [(0,"benign"),(1,"malignant")]:
        mask = yte.to_numpy() == label
        ax.scatter(coords[mask,0],coords[mask,1],label=name,alpha=.75)
    v = pca[-1].explained_variance_ratio_
    ax.set(xlabel=f"PC1 ({v[0]:.1%})",ylabel=f"PC2 ({v[1]:.1%})",title="Held-out samples projected into training PCA")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"pca.png",dpi=160)
    plt.close(fig)
    meta = {"seed":SEED,"samples":len(X),"features":X.shape[1],
            "train":len(Xtr),"test":len(Xte),
            "positive_class":"malignant","pca_variance_ratio":v.tolist()}
    (out/"run_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results")
    run(p.parse_args().out)
