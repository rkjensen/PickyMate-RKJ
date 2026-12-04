"""Leave-one-tomogram-out binary ranking benchmark from an explicit feature CSV.

Each row is one labelled candidate; true labels must come from an independent
annotation, not a model's predictions. No cross-tomogram label leakage.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from . import ranking,adaptive_ranking


def evaluate(df, embeddings, context=(), score="template_score", precision=.9):
    if not 0<precision<=1:raise ValueError("Precision target must be in (0,1].")
    if len(set(embeddings)&set(context)) or not embeddings:raise ValueError("Specify distinct embedding and context columns.")
    required=["tomogram","label",score]+list(embeddings)+list(context)
    if not set(required).issubset(df):raise ValueError("Missing benchmark columns.")
    if df.tomogram.isna().any() or not set(df.label.unique()).issubset({0,1}):raise ValueError("Tomogram names and binary 0/1 labels required.")
    if df.tomogram.nunique()<2:raise ValueError("At least two tomograms required.")
    a=df[list(embeddings)].to_numpy(float)
    c=df[list(context)].to_numpy(float)
    tm=df[score].to_numpy(float);y=df.label.to_numpy(int)
    if not np.isfinite(np.column_stack([a,c,tm])).all():raise ValueError("All benchmark values must be finite; use a common candidate set.")
    results=[];curves=[]
    for name in sorted(df.tomogram.unique()):
        test=df.tomogram.to_numpy()==name;train=~test
        if min(np.bincount(y[train],minlength=2))<2 or min(np.bincount(y[test],minlength=2))<1:
            raise ValueError(f"{name}: both classes required in held-out and training sets.")
        p,n=a[train&(y==1)],a[train&(y==0)]
        scores={"template":tm[test],"mahalanobis":-ranking.distances(p,a[test])+ranking.distances(n,a[test]),
                "shrinkage":-adaptive_ranking.distance(p,a[test],"shrinkage")+adaptive_ranking.distance(n,a[test],"shrinkage")}
        def model(blocks):
            x=[];z=[]
            for b in blocks:
                scaler=StandardScaler().fit(b[train])
                x.append(scaler.transform(b[train])/np.sqrt(b.shape[1]))
                z.append(scaler.transform(b[test])/np.sqrt(b.shape[1]))
            lr=LogisticRegression(C=1,class_weight="balanced",max_iter=1000).fit(np.column_stack(x),y[train])
            return lr.decision_function(np.column_stack(z))
        scores["embedding_logistic"]=model([a])
        if c.shape[1]:
            scores["context_logistic"]=model([c]);scores["combined"]=model([a,c,tm[:,None]])
        for method,s in scores.items():
            pp,rr,thresholds=precision_recall_curve(y[test],s)
            qualifying=rr[pp>=precision]
            # PR thresholds are chosen on test data for descriptive curves,
            # not advertised as deployable operating thresholds.
            results.append(dict(tomogram=name,method=method,average_precision=average_precision_score(y[test],s),
                                recall_at_precision=float(qualifying.max()) if len(qualifying) else 0,
                                precision_target=precision,n_train=int(train.sum()),n_test=int(test.sum())))
            curves.extend(dict(tomogram=name,method=method,precision=float(p),recall=float(r),threshold=float(t))
                          for p,r,t in zip(pp,rr,np.r_[thresholds,np.nan]))
    return pd.DataFrame(results),pd.DataFrame(curves)
