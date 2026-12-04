"""External STA result comparison, no fitted registration on evaluation data.

Input NPZ poses: uid, rotation (reference XYZ to observed XYZ), shift_xyz
(voxels from extraction center to true center). All maps must be in the
same pre-agreed frame, sampling and box. Use a separate calibration set
to establish conventions; this tool will not silently fit transformations.
"""
import argparse,json
from pathlib import Path
import numpy as np
import mrcfile
from scipy.spatial.transform import Rotation
from scipy import fft

def read_map(p):
    with mrcfile.open(p) as m:
        v=np.asarray(m.data,float).copy()
        a=np.array([m.voxel_size.x,m.voxel_size.y,m.voxel_size.z],float)
    if v.ndim!=3 or not np.isfinite(v).all() or not np.isfinite(a).all() or np.any(a<=0):raise ValueError("Invalid map")
    return v,a

def compare_maps(first,second):
    a,ap=read_map(first);b,bp=read_map(second)
    if a.shape!=b.shape or not np.allclose(ap,bp):raise ValueError("Map grids differ")
    A=fft.fftn(a);B=fft.fftn(b)
    z,y,x=np.meshgrid(*[fft.fftfreq(n,d=v) for n,v in zip(a.shape,ap[::-1])],indexing="ij")
    q=np.sqrt(x*x+y*y+z*z);step=1/max(np.asarray(a.shape)*ap[::-1])
    shells=np.rint(q/step).astype(int);rows=[]
    for i in range(1,int(.5/max(ap)/step)+1):
        m=shells==i
        den=np.sqrt((abs(A[m])**2).sum()*(abs(B[m])**2).sum())
        rows.append(dict(spatial_frequency=i*step,fsc=float(np.real((A[m]*B[m].conj()).sum())/den) if den else None))
    return dict(correlation=float(np.corrcoef(a.ravel(),b.ravel())[0,1]),fsc=rows)

def compare_poses(first,second):
    a=np.load(first,allow_pickle=False);b=np.load(second,allow_pickle=False)
    if len(set(a["uid"]))!=len(a["uid"]) or len(set(b["uid"]))!=len(b["uid"]) or set(a["uid"])!=set(b["uid"]):
        raise ValueError("Particle UID sets must match exactly")
    ids={v:i for i,v in enumerate(b["uid"])};j=[ids[v] for v in a["uid"]]
    R=a["rotation"];S=b["rotation"][j]
    for x in (R,S):
        if not np.allclose(x.transpose(0,2,1)@x,np.eye(3),atol=1e-5) or not np.allclose(np.linalg.det(x),1,atol=1e-5):raise ValueError("Improper rotations")
    angle=np.degrees(Rotation.from_matrix(R.transpose(0,2,1)@S).magnitude())
    shift=np.linalg.norm(a["shift_xyz"]-b["shift_xyz"][j],axis=1)
    return dict(n=len(j),median_angle_deg=float(np.median(angle)),median_shift_vox=float(np.median(shift)),p90_angle_deg=float(np.percentile(angle,90)))

def main():
    p=argparse.ArgumentParser();p.add_argument("--map-a",required=True);p.add_argument("--map-b",required=True);p.add_argument("--poses-a");p.add_argument("--poses-b");p.add_argument("--out",required=True)
    a=p.parse_args();r=compare_maps(a.map_a,a.map_b)
    if bool(a.poses_a)!=bool(a.poses_b):p.error("Provide both pose files")
    if a.poses_a:r["poses"]=compare_poses(a.poses_a,a.poses_b)
    Path(a.out).write_text(json.dumps(r,indent=2,allow_nan=False))
if __name__=="__main__":main()
