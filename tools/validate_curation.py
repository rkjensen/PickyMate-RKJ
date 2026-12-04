"""Tomogram-held-out curation benchmark with unique reference matching.

Training labels: maximum-cardinality bipartite matching at fixed radius.
Evaluation: ordered greedy matching (one hit per reference) at identical
candidate budgets. This is simulated annotation effort, not human timing.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from pickymate import ranking,adaptive_ranking
from validate_real_data import data,portal_truth,load_truth

def neighbors(x,truth,radius):
    tree=cKDTree(truth);groups=tree.query_ball_point(x,radius)
    return [sorted(g,key=lambda j:float(np.linalg.norm(x[i]-truth[j]))) for i,g in enumerate(groups)]

def labels_from_neighbors(groups,ntruth):
    rows=np.repeat(np.arange(len(groups)),[len(g) for g in groups])
    cols=np.array([j for g in groups for j in g],int)
    m=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(groups),ntruth))
    match=maximum_bipartite_matching(m,perm_type="column")
    return match>=0

def ranked_metrics(order,groups,ntruth,budgets):
    used=set();hits=[]
    for i in order:
        match=next((j for j in groups[i] if j not in used),None)
        hits.append(match is not None)
        if match is not None:used.add(match)
    h=np.asarray(hits,int);tp=np.cumsum(h);p=tp/np.arange(1,len(h)+1)
    return float((p*h).sum()/ntruth),[(min(b,len(h)),int(tp[min(b,len(h))-1])) for b in budgets]

def evaluate(datasets,out,budgets=(50,200,1000),repeats=5):
    rows=[];details={}
    for name,(xyz,emb,truth) in datasets.items():
        g=neighbors(xyz,truth,10);y=labels_from_neighbors(g,len(truth))
        details[name]=dict(candidates=len(xyz),truth=len(truth),unique_matchable=int(y.sum()),near_any=int(sum(bool(a) for a in g)))
        tr=[k for k in datasets if k!=name]
        arrays=[]
        def feat(x,a):
            rank=1-np.arange(len(x))/max(1,len(x)-1)
            nn=cKDTree(x).query(x,k=2)[0][:,1]
            return a,np.column_stack([rank,nn])
        E,C=feat(xyz,emb)
        for k in tr:
            tx,te,tt=datasets[k];ty=labels_from_neighbors(neighbors(tx,tt,10),len(tt))
            e,c=feat(tx,te);arrays.append((e,c,ty))
        A=np.vstack([a[0] for a in arrays]);B=np.vstack([a[1] for a in arrays]);Y=np.concatenate([a[2] for a in arrays])
        for budget in budgets:
            for rep in range(repeats):
                rng=np.random.default_rng(42+rep);ids=rng.choice(len(Y),budget,replace=False)
                yy=Y[ids]
                if min(yy.sum(),(~yy).sum())<2:continue
                P,N=A[ids][yy],A[ids][~yy]
                def model(combined):
                    scaler=StandardScaler().fit(A[ids]);x=scaler.transform(A[ids])/np.sqrt(A.shape[1]);z=scaler.transform(E)/np.sqrt(A.shape[1])
                    if combined:
                        c=StandardScaler().fit(B[ids])
                        x=np.column_stack([x,c.transform(B[ids])/np.sqrt(B.shape[1])])
                        z=np.column_stack([z,c.transform(C)/np.sqrt(B.shape[1])])
                    return LogisticRegression(C=1,class_weight="balanced",max_iter=1000).fit(x,yy).decision_function(z)
                scores={"candidate_order":C[:,0],"original_mahalanobis":-ranking.distances(P,E)+ranking.distances(N,E),
                    "shrinkage":-adaptive_ranking.distance(P,E,"shrinkage")+adaptive_ranking.distance(N,E,"shrinkage"),
                    "embedding_logistic":model(False),"combined":model(True)}
                for method,s in scores.items():
                    ap,counts=ranked_metrics(np.argsort(-s,kind="stable"),g,len(truth),(500,1000,2000))
                    for top,hit in counts:
                        rows.append(dict(tomogram=name,method=method,train_labels=budget,repeat=rep,reviewed=top,unique_true=hit,
                           precision=hit/top,recall_all=hit/len(truth),unique_AP_all=ap))
    df=pd.DataFrame(rows);df.to_csv(out/"curation_trials.csv",index=False)
    mean=df.groupby(["method","train_labels","reviewed"])[["precision","recall_all","unique_AP_all"]].mean().reset_index()
    mean.to_csv(out/"curation_summary.csv",index=False)
    report=dict(data=details,rows=mean.to_dict("records"),limitations="Two tomograms from same acquisition dataset; candidate list order is proxy for TM rank. Training labels from maximum cardinality matching, ambiguous assignments not biological truth; review metric uses ranked greedy matching. Not human effort or downstream STA.")
    (out/"curation_report.json").write_text(json.dumps(report,indent=2))
    print("CURATION RESULT "+json.dumps(report),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    truth=portal_truth(out);datasets={}
    for name,(x,e) in data().items():
        t=load_truth(truth[name],out/(name+"_truth.csv"))
        datasets[name]=(x-1,e,t)
    evaluate(datasets,out)
if __name__=="__main__":main()
