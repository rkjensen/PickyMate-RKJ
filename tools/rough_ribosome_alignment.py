"""Exploratory low-resolution orientation search on real TS_028 ribosomes.

Fit only frequencies below 1/65 A^-1. Display actual particle averages,
not reference density. Compare split halves and identically aligned offset
controls; held-out frequency band is diagnostic, not gold-standard FSC.
Reference is the independent mammalian 80S EMPIAR-10064 fixture.
"""
import argparse,json,time,subprocess
from pathlib import Path
import numpy as np
import mrcfile
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pickymate import structural
from validate_real_data import portal_truth,load_truth,portal_volume_url

N=32
P=np.eye(3)[::-1]
grid=np.indices((N,)*3,dtype=np.float32)-N//2
rad=np.sqrt(np.sum(grid**2,axis=0))
mask=rad<=11
shell=np.rint(rad[mask]).astype(int)
counts=np.bincount(shell)
weight=np.clip((11.5-rad[mask])/2.5,0,1).astype(np.float32)
def rotate(v,r):
    mat=P@r@P
    return affine_transform(v,mat,offset=N//2-mat@np.full(3,N//2),
                            order=1,output_shape=(N,)*3,prefilter=False).astype(np.float32)
def features(v):
    x=v[mask].astype(np.float32)
    # Remove spherically symmetric density, so a centered blob alone
    # cannot determine orientation.
    mu=np.bincount(shell,weights=x)/counts
    x=(x-mu[shell])*weight
    return x/(np.linalg.norm(x)+1e-12)
def fft_band(v,apix,lo,hi):
    f=np.fft.fftfreq(N,d=apix)
    q=np.sqrt(f[:,None,None]**2+f[None,:,None]**2+f[None,None,:]**2)
    return np.fft.ifftn(np.fft.fftn(v)*((q>=lo)&(q<=hi))).real.astype(np.float32)
def orientation_grid():
    # 60 approximately uniform viewing directions, 12 in-plane rotations.
    mats=[]
    for i in range(60):
        z=1-2*(i+.5)/60
        phi=i*np.pi*(3-np.sqrt(5))
        theta=np.arccos(z)
        for spin in range(12):
            mats.append(Rotation.from_euler("ZYZ",[phi,theta,spin*np.pi/6]).as_matrix())
    return np.asarray(mats)
def write_mrc(path,v,apix):
    with mrcfile.new(path,overwrite=True) as f:
        f.set_data(v.astype(np.float32));f.voxel_size=apix
def corr(a,b,region=mask):
    return float(np.corrcoef(a[region],b[region])[0,1])
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    parser.add_argument("--reference",required=True)
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    url=portal_volume_url()
    path=out/"TS_028.mrc"
    subprocess.run(["curl","-fL","--retry","2","--max-time","360","-o",str(path),url],check=True)
    truth=load_truth(portal_truth(out)["TS_028"],out/"truth.csv")
    rng=np.random.default_rng(42)
    with mrcfile.mmap(path,mode="r",permissive=True) as f:
        vol=f.data;apix=float(f.voxel_size.x);shape=np.asarray(vol.shape[::-1])
        assert tuple(shape)==(960,928,500) and abs(apix-13.48)<.03
        eligible=truth[np.all((truth>=32)&(truth<shape-32),axis=1)]
        chosen=eligible[rng.choice(len(eligible),512,replace=False)]
        direction=rng.normal(size=chosen.shape);direction/=np.linalg.norm(direction,axis=1)[:,None]
        control=chosen+direction*22
        valid=np.all((control>=18)&(control<shape-18),axis=1)&(cKDTree(truth).query(control)[0]>12)
        control=control[valid][:128]
        xyz=np.rint(np.vstack([chosen,control])).astype(int)
        cubes=[]
        for x in xyz:
            a,w=structural.aligned_crop(vol,x,N)
            assert np.all(w>.999)
            cubes.append((a-a.mean())/max(a.std(),1e-8))
        cubes=np.asarray(cubes,np.float32)
    with mrcfile.open(args.reference,permissive=True) as f:
        raw=np.array(f.data,dtype=np.float32);rp=float(f.voxel_size.x)
    assert raw.ndim==3 and np.isfinite(raw).all() and rp>0
    # Center reference on thresholded molecular density, resample to 13.48 A.
    edge=np.concatenate([raw[0].ravel(),raw[-1].ravel()])
    baseline=float(np.median(edge))
    raw-=baseline
    if abs(np.percentile(raw,1))>abs(np.percentile(raw,99)):raw=-raw
    pos=np.maximum(raw-np.percentile(raw,85),0)
    center=np.array([(np.indices(raw.shape,sparse=True)[k]*pos).sum()/pos.sum() for k in range(3)])
    # Pre-smooth for downsampling (anti-aliasing).
    raw=gaussian_filter(raw,max(0,apix/rp*.45))
    ref=affine_transform(raw,np.eye(3)*(apix/rp),offset=center-(apix/rp)*N//2,
                         output_shape=(N,)*3,order=1,prefilter=False)
    ref=(ref-ref.mean())/ref.std()
    # Fix contrast sign from the rotationally averaged central signal only.
    unaligned=cubes[:512].mean(0)
    sign=1 if unaligned[rad<6].mean()>unaligned[(rad>10)&(rad<13)].mean() else -1
    cubes*=sign
    unaligned*=sign
    ref_fit=fft_band(ref,apix,1/250,1/65)
    # Band-limit in observation frame before fitting. No high-frequency
    # template is used in the orientation search.
    fitted=np.array([fft_band(x,apix,1/250,1/65) for x in cubes])
    mats=orientation_grid()
    bank=np.array([features(rotate(ref_fit,r.T)) for r in mats],dtype=np.float32)
    particle_features=np.array([features(x) for x in fitted],dtype=np.float32)
    scores=particle_features@bank.T
    best=np.argmax(scores,axis=1)
    print("COARSE SEARCH",len(xyz),len(mats),float(np.median(scores[np.arange(len(xyz)),best])),flush=True)
    aligned=[];rotations=[];final_scores=[];heldout=[]
    perturb=[np.eye(3)]+[Rotation.from_rotvec(np.eye(3)[k]*np.deg2rad(s)).as_matrix()
                          for k in range(3) for s in (-15,15)]
    for i,k in enumerate(best):
        # Local orientation refinement without adapting the reference.
        options=[mats[k]@r for r in perturb]
        ss=[float(particle_features[i]@features(rotate(ref_fit,r.T))) for r in options]
        r=options[int(np.argmax(ss))]
        rotations.append(r);final_scores.append(max(ss))
        aligned.append(rotate(cubes[i],r))
        # Filter before interpolation to reduce leakage from the fit band.
        heldout.append(rotate(fft_band(cubes[i],apix,1/55,1/36),r))
    aligned=np.array(aligned);heldout=np.array(heldout)
    h1=aligned[:256].mean(0);h2=aligned[256:512].mean(0)
    avg=(h1+h2)/2;neg=aligned[512:].mean(0)
    hf1=heldout[:256].mean(0);hf2=heldout[256:512].mean(0);hfneg=heldout[512:].mean(0)
    hf=(hf1+hf2)/2
    # Same reference frame, same filter, no reference subtraction.
    maps={"aligned":avg,"half1":h1,"half2":h2,"aligned_control":neg,"unaligned":unaligned,
          "reference_65A":ref_fit,"reference_resampled":ref,"heldout_half1":hf1,
          "heldout_half2":hf2,"heldout_control":hfneg,"heldout_average":hf}
    for name,v in maps.items():write_mrc(out/(name+".mrc"),v,apix)
    np.savez(out/"orientations.npz",xyz=xyz,reference_to_observed=np.array(rotations),score=final_scores)
    report=dict(particles=512,controls=len(control),voxel_A=apix,reference_apix=rp,
        reference="EMPIAR-10064 mammalian 80S fixture",orientation_count=len(mats),
        fit_lowpass_A=65,heldout_band_A=[36,55],contrast_sign=sign,
        median_fit_score=float(np.median(final_scores[:512])),median_control_fit_score=float(np.median(final_scores[512:])),
        half_correlation=corr(h1,h2),heldout_half_correlation=corr(hf1,hf2),
        heldout_control_correlation=corr(hf,hfneg),
        reference_fit_correlation=corr(avg,ref_fit),control_reference_fit_correlation=corr(neg,ref_fit),
        unaligned_reference_correlation=corr(unaligned,ref_fit),
        elapsed_seconds=time.perf_counter()-start,
        warning="Shared low-resolution reference; not gold-standard FSC; no wedge or CTF correction; no translation search.")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("ROUGH ALIGNMENT "+json.dumps(report),flush=True)
    # Use modest display smoothing only; preserve unsmoothed MRCs.
    fig=Figure(figsize=(10,10),facecolor="white");FigureCanvasAgg(fig)
    fig.suptitle("Experimental 80S ribosomes | coarse reference alignment",fontsize=15)
    display=[("Reference (65 A fit)",ref_fit),("Unaligned",unaligned),("Aligned",avg),
             ("Half 1",h1),("Half 2",h2),("Aligned offset control",neg)]
    for i,(name,v) in enumerate(display):
        v=gaussian_filter(v,.6)
        lim=float(np.percentile(np.abs(v[mask]),98))
        if i in (3,4,5):lim=float(np.percentile(np.abs(gaussian_filter(avg,.6)[mask]),98))
        for j,s in enumerate((v[N//2],v[:,N//2,:],v[:,:,N//2])):
            ax=fig.add_subplot(6,3,i*3+j+1);ax.imshow(s,cmap="gray",vmin=-lim,vmax=lim)
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(("XY","XZ","YZ")[j])
            if j==0:ax.set_ylabel(name,fontsize=9)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(out/"alignment_slices.png",dpi=150)
    # Actual maps in a central slab mean, and a 3D surface montage.
    from skimage.measure import marching_cubes
    fig=Figure(figsize=(10,6),facecolor="white");FigureCanvasAgg(fig)
    for i,(name,v) in enumerate([("65 A reference",ref_fit),("Aligned 512 particles",avg),("Aligned offset controls",neg)]):
        v=gaussian_filter(v,.7)
        level=float(np.percentile(v[rad<=10],75))
        v=np.where(rad<12,v,min(float(v.min()),level-1e-5))
        for j,(elev,azim) in enumerate([(15,30),(15,120)]):
            ax=fig.add_subplot(2,3,j*3+i+1,projection="3d")
            try:
                verts,faces,_,_=marching_cubes(v,level=level)
                ax.plot_trisurf(verts[:,2],verts[:,1],faces,verts[:,0],color="#8da9bf",linewidth=0,shade=True)
            except ValueError:pass
            ax.set_xlim(4,28);ax.set_ylim(4,28);ax.set_zlim(4,28);ax.set_box_aspect((1,1,1))
            ax.view_init(elev=elev,azim=azim);ax.set_axis_off()
            if j==0:ax.set_title(name)
    fig.suptitle("Illustrative isosurfaces (individual percentile thresholds)")
    fig.tight_layout();fig.savefig(out/"alignment_surfaces.png",dpi=150)

if __name__=="__main__":main()
