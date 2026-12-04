"""Educational regression benchmark on the public sklearn diabetes dataset."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

def run(out):
    X,y=load_diabetes(return_X_y=True,scaled=False)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42)
    cv=KFold(5,shuffle=True,random_state=42)
    models={
        "baseline":(DummyRegressor(),{}),
        "linear":(make_pipeline(StandardScaler(),LinearRegression()),{}),
        "ridge":(make_pipeline(StandardScaler(),Ridge()),{"ridge__alpha":[.01,.1,1,10,100]}),
        "lasso":(make_pipeline(StandardScaler(),Lasso(max_iter=20000)),{"lasso__alpha":[.01,.1,1,10,100]})
    }
    rows=[]
    for name,(model,params) in models.items():
        search=GridSearchCV(model,params,cv=cv,scoring="neg_root_mean_squared_error",error_score="raise")
        search.fit(Xtr,ytr)
        pred=search.predict(Xte)
        rows.append(dict(model=name,cv_rmse=-search.best_score_,test_rmse=root_mean_squared_error(yte,pred),test_mae=mean_absolute_error(yte,pred),test_r2=r2_score(yte,pred),parameters=str(search.best_params_)))
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/"regression_metrics.csv",index=False)
    print(df.to_string(index=False))
    return df

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/regression")
    run(p.parse_args().out)
