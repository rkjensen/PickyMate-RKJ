"""Mask-conditioned 3D point statistics (voxel-center null, no edge correction).

Simulate the same number of particles uniformly in the accessible mask.
Observed and null curves share geometry; not a membrane-surface null.
"""
import numpy as np
from scipy.spatial import cKDTree


def analyze(xyz,mask,apix,bins,simulations=99,seed=0):
    xyz=np.asarray(xyz,float);bins=np.asarray(bins,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<2 or not np.isfinite(xyz).all():raise ValueError("At least two finite XYZ particles required.")
    if not np.isfinite(apix) or apix<=0 or len(bins)<2 or bins[0]<0 or not np.all(np.diff(bins)>0) or not np.isfinite(bins).all():raise ValueError("Invalid voxel size or distance bins.")
    if not 1<=simulations<=999:raise ValueError("Use 1–999 simulations.")
    if mask.ndim!=3 or not np.all(np.isin(mask,[0,1])):raise ValueError("Binary 3D mask required.")
    zyx=np.rint(xyz[:,::-1]).astype(int)
    if np.any(zyx<0) or np.any(zyx>=mask.shape) or not np.all(mask[tuple(zyx.T)]):raise ValueError("All observed particles must be in accessible mask.")
    if len(np.unique(zyx,axis=0))!=len(xyz):raise ValueError("Remove duplicate voxel centers first.")
    accessible=np.flatnonzero(mask)
    if len(accessible)<len(xyz):raise ValueError("Insufficient accessible voxels.")
    def stats(x):
        tree=cKDTree(x*apix)
        nn=tree.query(x*apix,k=2)[0][:,1]
        # count_neighbors counts ordered pairs and self; self cancels in
        # differences of cumulative counts for bins starting at >=0.
        cum=tree.count_neighbors(tree,bins)
        pairs=np.diff(cum)/2
        return float(nn.mean()),pairs
    nn,obs=stats(xyz);rng=np.random.default_rng(seed)
    sim_nn=[];sim_pairs=[]
    for _ in range(simulations):
        ix=rng.choice(accessible,len(xyz),replace=False)
        points=np.array(np.unravel_index(ix,mask.shape)).T[:,::-1]
        a,b=stats(points);sim_nn.append(a);sim_pairs.append(b)
    sim_pairs=np.asarray(sim_pairs);mean=sim_pairs.mean(0)
    return dict(edges_A=bins.tolist(),observed_pairs=obs.tolist(),null_mean_pairs=mean.tolist(),
                pair_enrichment=np.divide(obs,mean,out=np.full_like(mean,np.nan),where=mean>0).tolist(),
                null_low=np.quantile(sim_pairs,.025,axis=0).tolist(),null_high=np.quantile(sim_pairs,.975,axis=0).tolist(),
                observed_mean_nn_A=nn,null_mean_nn_A=float(np.mean(sim_nn)),
                clustering_p=(1+sum(x<=nn for x in sim_nn))/(simulations+1),
                simulations=simulations,seed=seed)
