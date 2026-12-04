"""Omit the 40S subunit from orientation and shift fitting.

LSU atomic model only in fitting. SSU atomic density is used exclusively
for final evaluation/figure, never in mask construction or alignment.
All displayed experimental maps are averages of real, unmasked densities.
"""
import argparse,json,time,subprocess,re
from pathlib import Path
import numpy as np
import mrcfile,gemmi
from scipy import fft
from scipy.ndimage import affine_transform,gaussian_filter,distance_transform_edt
from scipy.spatial import cKDTree
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pickymate import structural
from validate_real_data import portal_truth,load_truth,portal_volume_url
from rough_ribosome_alignment import orientation_grid,rotate,write_mrc,N,rad,P
from bias_controlled_alignment import setup,filt,empirical_weight,support

def atomic_maps(path,apix):
    b=gemmi.cif.read(str(path)).sole_block()
    ent={str(r[0]):str(r[1]).strip("'\"") for r in b.find("_entity.",["id","pdbx_description"])}
    def subunit(s):
        s=s.lower()
        if re.search(r"\b60s\b|\b25s\b|\b5[.]8s\b|\b5s\b|large (ribosomal )?subunit",s):return 60
        if re.search(r"\b40s\b|\b18s\b|small (ribosomal )?subunit",s):return 40
        return 0
    types={k:subunit(v) for k,v in ent.items()}
    coords={60:[],40:[]};weights={60:[],40:[]}
    atoms=b.find("_atom_site.",["label_entity_id","type_symbol","Cartn_x","Cartn_y","Cartn_z"])
    for row in atoms:
        k=types.get(str(row[0]),0)
        if not k:continue
        coords[k].append([float(row[i]) for i in (2,3,4)])
        weights[k].append({"C":6,"N":7,"O":8,"P":15,"S":16}.get(str(row[1]).upper(),6))
    coords={k:np.asarray(v) for k,v in coords.items()}
    print("MODEL CHAINS",json.dumps({str(k):[v for e,v in ent.items() if types[e]==k] for k in (60,40)}),flush=True)
    assert len(coords[60])>90000 and len(coords[40])>40000
    center=np.average(coords[60],axis=0,weights=weights[60])
    maps={}
    for k in (60,40):
        ix=np.rint((coords[k]-center)/apix+N//2).astype(int)[:,::-1]
        assert np.all(ix>=0) and np.all(ix<N)
        v=np.zeros((N,)*3,np.float32)
        np.add.at(v,tuple(ix.T),weights[k]);maps[k]=gaussian_filter(v,.9)
    return maps,{"LSU_atoms":len(coords[60]),"SSU_atoms":len(coords[40])}

def obs(v,q,w):
    return fft.ifftn(fft.fftn(v)*((q>=1/250)&(q<=1/60))*w).real.astype(np.float32)

def mask_lsu(v):
    # The fitting support depends only on the LSU, with a soft boundary.
    core=v>v.max()*.12
    dist=distance_transform_edt(~core)
    return np.clip((2.5-dist)/2,0,1).astype(np.float32)

def align(cubes,lsu,q,w,mats,label):
    mask=mask_lsu(lsu)
    low=filt(lsu,q,1/250,1/60)
    # Fit only within rotated LSU support; omit SSU completely.
    region=rad<=14
    tm=[];ms=[]
    for r in mats:
        m=rotate(mask,r.T)[region]
        t=obs(rotate(low,r.T),q,w)[region]
        t=t-(t*m).sum()/m.sum()
        tm.append(t*m/max(np.sqrt((t*t*m).sum()),1e-8));ms.append(m)
    T=np.asarray(tm,np.float32);M=np.asarray(ms,np.float32);s=M.sum(1)
    X=np.array([obs(a,q,w)[region] for a in cubes],np.float32)
    num=X@T.T
    den=np.sqrt(np.maximum((X*X)@M.T-(X@M.T)**2/s,1e-7))
    scores=num/den;best=scores.argmax(1)
    total=np.zeros((N,)*3,np.float64);hf=np.zeros_like(total)
    rotations=[];offsets=[]
    cache={}
    for i,k in enumerate(best):
        r=mats[k]
        if k not in cache:
            m=rotate(mask,r.T);t=obs(rotate(low,r.T),q,w)
            t=(t-(m*t).sum()/m.sum())*m
            cache[k]=(m,fft.fftn(t))
        m,tf=cache[k]
        x=obs(cubes[i],q,w);cc=fft.ifftn(fft.fftn(x)*tf.conj()).real
        shifts=np.arange(-2,3);z=np.array([shifts[j] for j in np.unravel_index(cc[np.ix_(shifts%N,shifts%N,shifts%N)].argmax(),(5,5,5))])
        mat=P@r@P;off=N//2+z-mat@np.full(3,N//2)
        total+=affine_transform(cubes[i],mat,offset=off,order=1,prefilter=False)
        hf+=affine_transform(filt(cubes[i],q,1/45,1/36),mat,offset=off,order=1,prefilter=False)
        rotations.append(r);offsets.append(z[::-1])
    print("LSU FIT",label,len(cubes),float(np.median(scores[np.arange(len(cubes)),best])),flush=True)
    return (total/len(cubes)).astype(np.float32),(hf/len(cubes)).astype(np.float32),float(np.median(scores[np.arange(len(cubes)),best])),np.asarray(rotations),np.asarray(offsets)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--model",required=True)
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter();rng=np.random.default_rng(42)
    url=portal_volume_url();path=out/"TS_028.mrc"
    subprocess.run(["curl","-fL","--retry","2","--max-time","360","-o",str(path),url],check=True)
    truth=load_truth(portal_truth(out)["TS_028"],out/"truth.csv")
    tree=cKDTree(truth);split=np.median(truth[:,0]);groups=[];controls=[]
    with mrcfile.mmap(path,mode="r",permissive=True) as f:
        vol=f.data;apix=float(f.voxel_size.x);shape=np.asarray(vol.shape[::-1]);q,sh=setup(apix)
        eligible=truth[np.all((truth>=35)&(truth<shape-35),axis=1)]
        for side in (-1,1):
            points=eligible[(eligible[:,0]-split)*side>36];points=points[rng.permutation(len(points))[:1400]]
            pos=[];neg=[]
            for x in points:
                for _ in range(30):
                    d=rng.normal(size=3);d/=np.linalg.norm(d);c=x+d*rng.uniform(24,42)
                    if np.all(c>=35) and np.all(c<shape-35) and (c[0]-split)*side>36 and tree.query(c)[0]>13:
                        pos.append(x);neg.append(c);break
            def load(points):
                arr=[]
                for pt in np.rint(points).astype(int):
                    a,w=structural.aligned_crop(vol,pt,N);assert np.all(w>.999)
                    arr.append((a-a.mean())/max(a.std(),1e-8))
                return np.asarray(arr,np.float32)
            groups.append(load(pos));controls.append(load(neg))
    sign=1 if groups[0].mean(0)[rad<6].mean()>groups[0].mean(0)[(rad>10)&(rad<13)].mean() else -1
    for g in groups+controls:g*=sign
    maps,atom_count=atomic_maps(args.model,apix);lsu=maps[60];ssu=maps[40];mats=orientation_grid()
    # No SSU model or mask is passed into align().
    a=[];b=[]
    for i in range(2):
        w=empirical_weight(controls[i],q,sh)
        a.append(align(groups[i],lsu,q,w,mats,f"particle-{i+1}"))
        b.append(align(controls[i],lsu,q,w,mats,f"control-{i+1}"))
    avg=(a[0][0]+a[1][0])/2;ctrl=(b[0][0]+b[1][0])/2
    # SSU evaluation defined from atomic model, not optimized against the data.
    # Select SSU-exclusive area distant from any LSU density.
    lcore=lsu>lsu.max()*.10
    sroi=(ssu>ssu.max()*.20)&(distance_transform_edt(~lcore)>2)
    assert sroi.sum()>15
    local=(gaussian_filter(ssu,1.)>ssu.max()*.025)&(distance_transform_edt(~lcore)>1.5)
    def corr(x,y,mask):return float(np.corrcoef(x[mask],y[mask])[0,1])
    def excess(x):
        rr=rad[sroi];background=np.abs(rad[:, :, :,None]-rr[None,None,None,:]).min(3)<.5
        background=background&~local&~lcore
        return float(x[sroi].mean()-x[background].mean())
    model60=filt(lsu,q,0,1/60);model40=filt(ssu,q,0,1/60)
    report=dict(particles=[len(g) for g in groups],controls=[len(g) for g in controls],voxel_A=apix,
      **atom_count,fit_cutoff_A=60,SSU_exclusive_voxels=int(sroi.sum()),SSU_local_voxels=int(local.sum()),
      particle_fit_scores=[v[2] for v in a],control_fit_scores=[v[2] for v in b],
      SSU_roi_density_halves=[excess(v[0]) for v in a],SSU_roi_density_control_halves=[excess(v[0]) for v in b],
      SSU_local_half_corr=corr(a[0][0],a[1][0],local),SSU_control_half_corr=corr(b[0][0],b[1][0],local),
      SSU_model_corr=corr(avg,model40,local),SSU_model_control_corr=corr(ctrl,model40,local),
      SSU_heldout_half_corr=corr(a[0][1],a[1][1],local),SSU_heldout_control_corr=corr(b[0][1],b[1][1],local),
      elapsed_seconds=time.perf_counter()-t0,warning="LSU-only fit; spatial/frequency leakage and annotation selection bias not excluded. No physical wedge or CTF correction.")
    for name,v in {"lsu_model":model60,"ssu_omitted_model":model40,"experimental":avg,"half1":a[0][0],"half2":a[1][0],"control":ctrl,"ssu_roi":sroi.astype(float),"heldout_half1":a[0][1],"heldout_half2":a[1][1]}.items():write_mrc(out/(name+".mrc"),v,apix)
    for i,v in enumerate(a):np.savez(out/f"orientations_half{i+1}.npz",rot=v[3],offset_xyz=v[4])
    (out/"report.json").write_text(json.dumps(report,indent=2));print("LSU OMIT RESULT "+json.dumps(report),flush=True)
    fig=Figure(figsize=(9,10),facecolor="white");FigureCanvasAgg(fig)
    fig.suptitle("60S-only fitting | 40S subunit omitted from alignment",fontsize=14)
    rows=[("LSU fit model",model60),("Omitted SSU model",model40),("Experimental",avg),("Half 1",a[0][0]),("Half 2",a[1][0]),("Matched controls",ctrl)]
    lim=np.percentile(np.abs(gaussian_filter(avg,.6)[rad<14]),98)
    # Slice indices from the omitted model chosen for display ONLY, not alignment.
    c=np.rint(np.array([(np.indices(ssu.shape,sparse=True)[k]*ssu).sum()/ssu.sum() for k in range(3)])).astype(int)
    for i,(name,v) in enumerate(rows):
        v=gaussian_filter(v,.6);vl=np.percentile(np.abs(v[rad<14]),98) if i<2 else lim
        for j,(s,m) in enumerate(zip((v[c[0]],v[:,c[1],:],v[:,:,c[2]]),(sroi[c[0]],sroi[:,c[1],:],sroi[:,:,c[2]]))):
            ax=fig.add_subplot(len(rows),3,i*3+j+1);ax.imshow(s,cmap="gray",vmin=-vl,vmax=vl)
            if m.any() and not m.all():ax.contour(m,levels=[.5],colors=["#36b4d8"],linewidths=.7)
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(("XY","XZ","YZ")[j])
            if j==0:ax.set_ylabel(name,fontsize=9)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(out/"lsu_omission.png",dpi=150)
if __name__=="__main__":main()
