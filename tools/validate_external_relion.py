"""Independent RELION 3.x fixed-pose reconstruction on the same real crops.

Not a RELION 5 tilt-space refinement or an independent orientation search.
A phantom calibration runs first to expose sign/handedness errors.
"""
from pathlib import Path
import argparse,subprocess,json
import numpy as np
import pandas as pd
import mrcfile,starfile
from scipy.spatial.transform import Rotation
from scipy.ndimage import affine_transform,gaussian_filter
from pickymate import wedge_preview as w, structural
from validate_real_data import portal_truth,load_truth,portal_volume_url
from rough_ribosome_alignment import orientation_grid
from compare_external_sta import compare_maps

def write(path,a,apix):
    with mrcfile.new(path,overwrite=True) as f:f.set_data(np.asarray(a,np.float32));f.voxel_size=apix

def run_relion(folder,cubes,R,d,apix):
    folder.mkdir(parents=True,exist_ok=True)
    names=[]
    for i,x in enumerate(cubes):
        p=folder/f"particle_{i:04d}.mrc";write(p,x,apix);names.append(str(p.resolve()))
    # R: ref->observed; RELION metadata rotation is its transpose.
    angles=Rotation.from_matrix(np.asarray(R).transpose(0,2,1)).as_euler("ZYZ",degrees=True)
    tab=pd.DataFrame({"rlnImageName":names,"rlnOpticsGroup":1,
       "rlnAngleRot":angles[:,0],"rlnAngleTilt":angles[:,1],"rlnAnglePsi":angles[:,2],
       "rlnOriginXAngst":-np.asarray(d)[:,0]*apix,"rlnOriginYAngst":-np.asarray(d)[:,1]*apix,"rlnOriginZAngst":-np.asarray(d)[:,2]*apix})
    optics=pd.DataFrame({"rlnOpticsGroupName":["optics1"],"rlnOpticsGroup":[1],"rlnImagePixelSize":[apix],
        "rlnImageSize":[cubes[0].shape[0]],"rlnImageDimensionality":[3],"rlnVoltage":[300.],"rlnSphericalAberration":[2.7],"rlnAmplitudeContrast":[.07]})
    star=folder/"particles.star";starfile.write({"optics":optics,"particles":tab},star,overwrite=True)
    result=folder/"relion.mrc"
    cmd=["relion_reconstruct","--i",str(star),"--o",str(result),"--angpix",str(apix),"--3d_rot","--sym","C1"]
    subprocess.run(cmd,check=True)
    n=cubes[0].shape[0];p=w.P
    a=[]
    for x,r,delta in zip(cubes,R,d):
        mat=p@r@p
        a.append(affine_transform(x,mat,offset=n//2+np.asarray(delta)[::-1]-mat@np.full(3,n//2),order=1,prefilter=False))
    own=folder/"pickymate.mrc";write(own,np.mean(a,axis=0),apix)
    return compare_maps(own,result)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--reference",required=True)
    a=p.parse_args();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42);n=32;apix=13.4808
    # asymmetric phantom, exact cardinal poses and nonzero shifts.
    zz,yy,xx=np.indices((n,)*3)-n//2
    phantom=(np.exp(-((xx-5)**2+(yy-2)**2+(zz+3)**2)/8)+.6*np.exp(-((xx+4)**2+(yy+5)**2+(zz-2)**2)/4)).astype(np.float32)
    R=Rotation.from_euler("ZYZ",[[0,0,0],[90,90,0],[0,90,90],[180,90,90]],degrees=True).as_matrix()
    d=np.array([[1,0,0],[-1,2,0],[0,-1,2],[2,1,-1]])
    cubes=[np.roll(w.rotate(phantom,r.T),s[::-1],axis=(0,1,2)) for r,s in zip(R,d)]
    phantom_result=run_relion(out/"phantom",cubes,R,d,apix)
    print("RELION PHANTOM "+json.dumps(phantom_result),flush=True)
    # Do not silently search alternative coordinate transforms on test data.
    if phantom_result["correlation"]<.90:raise RuntimeError("Fixed-pose calibration failed; inspect sign and rotation conventions.")
    path=out/"TS_028.mrc"
    subprocess.run(["curl","-fL","--retry","2","--max-time","360","-o",str(path),portal_volume_url()],check=True)
    truth=load_truth(portal_truth(out)["TS_028"],out/"truth.csv")
    with mrcfile.mmap(path,mode="r",permissive=True) as f:
        apix=float(f.voxel_size.x);shape=np.asarray(f.data.shape[::-1])
        pts=truth[np.all((truth>=32)&(truth<shape-32),axis=1)]
        pts=pts[rng.choice(len(pts),64,replace=False)]
        cubes=[]
        for x in pts:
            v,s=structural.aligned_crop(f.data,np.rint(x),n)
            cubes.append((v-v.mean())/v.std())
    with mrcfile.open(a.reference,permissive=True) as f:
        v=np.asarray(f.data,float).copy();rp=float(f.voxel_size.x)
    v=gaussian_filter(v,.8);v-=np.median(v[0])
    if abs(np.percentile(v,1))>abs(np.percentile(v,99)):v=-v
    ref=affine_transform(v,np.eye(3)*apix/rp,offset=np.array(v.shape)//2-n//2*apix/rp,output_shape=(n,)*3,order=1)
    g=np.indices((n,)*3)-n//2;rr=np.sqrt(np.sum(g*g,axis=0));avg=np.mean(cubes,axis=0)
    sign=1 if avg[rr<6].mean()>avg[(rr>10)&(rr<13)].mean() else -1
    cubes=np.asarray(cubes)*sign
    mats=orientation_grid()[::3]
    bank,band=w.bank(ref,mats,np.ones((n,)*3),cutoff=apix/65)
    poses=[w.search(x,bank,band,mats) for x in cubes]
    R=np.array([p[0] for p in poses]);d=np.array([p[1] for p in poses])
    real=run_relion(out/"experimental",cubes,R,d,apix)
    np.savez(out/"poses.npz",uid=np.arange(len(cubes)),rotation=R,shift_xyz=d,centers_xyz=pts)
    report=dict(phantom=phantom_result,experimental=real,particles=len(cubes),
        scope="Same 64 experimental crops and fixed PickyMate poses, RELION reconstruction without CTF. No independent RELION orientation refinement or modern tilt-space STA.")
    (out/"external_report.json").write_text(json.dumps(report,indent=2));print("RELION RESULT "+json.dumps(report),flush=True)
if __name__=="__main__":main()
