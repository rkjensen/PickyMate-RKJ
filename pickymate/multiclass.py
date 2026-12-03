"""Multiclass suggestions with explicit training sets and optional context.

The feature scaler is fitted on labels only. The embedding and context blocks
are normalized by their dimensionality so 1024 embedding channels do not
automatically overwhelm a handful of physical descriptors.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def predict(train_emb, labels, target_emb, train_context=None, target_context=None, context_weight=1.):
    x, z = np.asarray(train_emb,float), np.asarray(target_emb,float)
    labels = np.asarray(labels,str)
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or not x.shape[1] or len(x) != len(labels):
        raise ValueError("Incompatible embedding matrices.")
    if not np.isfinite(x).all() or not np.isfinite(z).all() or not len(z):
        raise ValueError("Finite training and target embeddings required.")
    classes, counts = np.unique(labels,return_counts=True)
    if len(classes)<2 or min(counts)<2:
        raise ValueError("Provide at least two labelled classes with two or more examples each.")
    if not np.isfinite(context_weight) or context_weight < 0:
        raise ValueError("Context weight must be nonnegative and finite.")
    def scale(a,b):
        scaler=StandardScaler().fit(a)
        return scaler.transform(a)/np.sqrt(a.shape[1]),scaler.transform(b)/np.sqrt(a.shape[1])
    x,z=scale(x,z)
    if train_context is not None:
        a,b=np.asarray(train_context,float),np.asarray(target_context,float)
        if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or len(a)!=len(x) or len(b)!=len(z):
            raise ValueError("Context matrix shape mismatch.")
        if a.shape[1]:
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Missing or non-finite context features; regenerate or deselect those columns.")
            a,b=scale(a,b)
            x,z=np.column_stack([x,a*context_weight]),np.column_stack([z,b*context_weight])
    model=LogisticRegression(C=1.,class_weight="balanced",max_iter=1000)
    model.fit(x,labels)
    p=model.predict_proba(z)
    order=np.sort(p,axis=1)
    result=pd.DataFrame({"suggested_set":model.classes_[p.argmax(axis=1)],
                         "confidence":order[:,-1],"uncertainty":1-(order[:,-1]-order[:,-2])})
    for i,c in enumerate(model.classes_):
        result["p:"+c]=p[:,i]
    return result
