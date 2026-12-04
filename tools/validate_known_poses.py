"""Known-pose benchmark with actual experimental background crops.
Uses nominal TS_028 tilt angles if available; explicit fallback reported.
Forward model is idealized central-slice transfer, not full tilt reconstruction.
"""
from pathlib import Path
import argparse,json,subprocess,time
import numpy as np
import mrcfile
from scipy import fft
from scipy.ndimage import gaussian_filter,shift
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from pickymate import wedge_preview as w, structural
from validate_real_data import portal_truth,load_truth,portal_volume_url,read_url
from rough_ribosome_alignment import orientation_grid
from bias_controlled_alignment import seed_ref
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--reference",required=True)
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(71);n=32;t=time.perf_counter()
    geo={"source":"explicit simulated tilt list","axis_assumption_deg_from_y":0}
    angles=np.arange(-60,61,3)
    try:
        from cryoet_data_portal import Client,TiltSeries
        ts=list(TiltSeries.find(Client(),[TiltSeries.run.dataset_id==10000,TiltSeries.run.name=="TS_028"]))
        ts=[x for x in ts if x.https_angle_list and x.deposition_id==10000]
        if len(ts)!=1:raise ValueError(f"{len(ts)} author tilt lists found")
        raw=read_url(ts[0].https_angle_list)
        (out/"tilts.rawtlt").write_bytes(raw)
        angles=np.loadtxt(out/"tilts.rawtlt").reshape(-1)
        geo.update(source=ts[0].https_angle_list,reported_tilt_axis=ts[0].tilt_axis,axis_note="Reconstruction Y assumed; detector-to-reconstruction transform not validated.")
    except Exception as e:geo["metadata_blocker"]=str(e)
    geo.update(n_tilts=len(angles),min_deg=float(angles.min()),max_deg=float(angles.max()))
    path=out/"TS_028.mrc"
    subprocess.run(["curl","-fL","--retry","2","--max-time","360","-o",str(path),portal_volume_url()],check=True)
    truth=load_truth(portal_truth(out)["TS_028"],out/"truth.csv");tree=cKDTree(truth)
    with mrcfile.mmap(path,mode="r",permissive=True) as f:
        v=f.data;apix=float(f.voxel_size.x);shape=np.asarray(v.shape[::-1]);bg=[]
        for pt in truth[rng.permutation(len(truth))]:
            d=rng.normal(size=3);d/=np.linalg.norm(d);c=pt+d*32
            if np.all(c>32) and np.all(c<shape-32) and tree.query(c)[0]>18:
                a,s=structural.aligned_crop(v,c,n)
                if np.all(s>.999) and a.std()>0:bg.append((a-a.mean())/a.std())
            if len(bg)==48:break
    assert len(bg)==48
    with mrcfile.open(args.reference,permissive=True) as f:
        from scipy.ndimage import affine_transform
        a=np.array(f.data,dtype=np.float32);rp=float(f.voxel_size.x)
    a-=np.median(a[0]);a=gaussian_filter(a,.8)
    if abs(np.percentile(a,1))>abs(np.percentile(a,99)):a=-a
    ref=affine_transform(a,np.eye(3)*apix/rp,offset=np.array(a.shape)//2-n//2*apix/rp,output_shape=(n,)*3,order=1)
    ref-=ref.mean();ref/=ref.std()
    mats=orientation_grid()[::3]
    H=w.transfer(n,angles);ones=np.ones_like(H)
    # Both exact grid poses and perturbed unseen poses.
    indices=rng.integers(len(mats),size=48);R=mats[indices].copy()
    R[24:]=R[24:]@Rotation.from_rotvec(rng.normal(size=(24,3))*.11).as_matrix()
    offsets=rng.integers(-2,3,size=(48,3))
    B0,band=w.bank(ref,mats,ones);B1,_=w.bank(ref,mats,H)
    rows=[];maps={}
    for snr in (0.25,1.0,4.0):
        cubes=[]
        for i in range(48):
            x=w.forward(ref,R[i],H);x=np.roll(x,offsets[i][::-1],axis=(0,1,2))
            x=x/max(x.std(),1e-8)*np.sqrt(snr)+bg[i]
            cubes.append(x.astype(np.float32))
        for label,B in (("unweighted",B0),("wedge_aware",B1)):
            poses=[];ds=[];scores=[]
            for x in cubes:
                r,d,s=w.search(x,B,band,mats);poses.append(r);ds.append(d);scores.append(s)
            err=np.degrees(Rotation.from_matrix(np.asarray(poses).transpose(0,2,1)@R).magnitude())
            terr=np.linalg.norm(np.asarray(ds)-offsets,axis=1)
            wa,plain,support=w.weighted_average(cubes,poses,ds,angles)
            def corr(x):return float(np.corrcoef(x.ravel(),ref.ravel())[0,1])
            row=dict(snr_variance=snr,method=label,median_angle_deg=float(np.median(err)),median_translation_vox=float(np.median(terr)),
                fraction_within_30deg=float(np.mean(err<30)),fraction_translation_within_1vox=float(np.mean(terr<=1)),
                grid_median_angle=float(np.median(err[:24])),off_grid_median_angle=float(np.median(err[24:])),plain_map_corr=corr(plain),weighted_map_corr=corr(wa))
            rows.append(row);print("POSE BENCHMARK "+json.dumps(row),flush=True)
            maps[f"{label}_{snr}"]=wa
        oracle,plain,support=w.weighted_average(cubes,R,offsets,angles)
        rows.append(dict(snr_variance=snr,method="known_pose_oracle",weighted_map_corr=corr(oracle),plain_map_corr=corr(plain)))
    report=dict(dataset="TS_028 experimental backgrounds plus injected reference",geometry=geo,n_per_condition=48,rows=rows,elapsed_s=time.perf_counter()-t,
      limitation="Same reference used for injection and fitting; orientation grid favorable for 24 cases, no CTF, actual reconstruction-axis not verified. Not biological alignment.")
    (out/"pose_report.json").write_text(json.dumps(report,indent=2));print("POSE RESULT "+json.dumps(report),flush=True)
    for name,v in {"reference":ref,**maps}.items():
        with mrcfile.new(out/(name+".mrc")) as f:f.set_data(v.astype(np.float32));f.voxel_size=apix
    fig=Figure(figsize=(8,4));FigureCanvasAgg(fig)
    ax=fig.add_subplot(121);bx=fig.add_subplot(122)
    for name in ("unweighted","wedge_aware"):
        rr=[r for r in rows if r["method"]==name]
        ax.plot([r["snr_variance"] for r in rr],[r["median_angle_deg"] for r in rr],"o-",label=name)
        bx.plot([r["snr_variance"] for r in rr],[r["weighted_map_corr"] for r in rr],"o-",label=name)
    ax.set_ylabel("Median angular error (deg)");bx.set_ylabel("Map correlation")
    for a in (ax,bx):a.set_xscale("log");a.set_xlabel("Injected signal/background variance");a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/"pose_benchmark.png",dpi=150)
if __name__=="__main__":main()
