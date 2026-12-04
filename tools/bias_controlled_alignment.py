"""Bias-controlled exploratory refinement of experimental TS_028 ribosomes.

Spatially separated half sets, low-resolution common seed (100 A), independent
updates, matched controls, and independent random-density starts. Fourier
directional weighting is estimated from controls, NOT a measured tilt wedge.
No reference is added to an output map. All averages use measured density.
"""
import argparse,json,time,subprocess
from pathlib import Path
import numpy as np
import mrcfile
from scipy import fft
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pickymate import structural
from validate_real_data import portal_truth,load_truth,portal_volume_url
from rough_ribosome_alignment import orientation_grid,rotate,write_mrc,N,rad,P

def setup(apix):
    f=fft.fftfreq(N,d=apix)
    q=np.sqrt(f[:,None,None]**2+f[None,:,None]**2+f[None,None,:]**2)
    shell=np.rint(q*N*apix).astype(int)
    return q,shell

def filt(x,q,lo,hi):
    return fft.ifftn(fft.fftn(x,axes=(-3,-2,-1))*((q>=lo)&(q<=hi)),axes=(-3,-2,-1)).real.astype(np.float32)

# Smooth molecular support; subtract spherical average only for orientation scores.
support=np.clip((12-rad)/3,0,1).astype(np.float32)
inside=rad<=11
rs=np.rint(rad[inside]).astype(int)
cnt=np.bincount(rs)
def feat(x):
    a=x[inside]
    a=(a-(np.bincount(rs,weights=a)/cnt)[rs])*support[inside]
    return a/(np.linalg.norm(a)+1e-8)

def empirical_weight(cubes,q,shell):
    # Directional power in background crops relative to the shell mean.
    # Smooth the estimate and limit its dynamic range. No claimed physical CTF.
    power=np.zeros(q.shape,np.float64)
    for x in cubes[:256]:
        power+=abs(fft.fftn(x*support))**2
    power=gaussian_filter(power/max(1,min(256,len(cubes))),.8,mode="wrap")
    means=np.bincount(shell.ravel(),weights=power.ravel())/np.maximum(np.bincount(shell.ravel()),1)
    rel=power/(means[shell]+1e-12)
    return np.sqrt(np.clip(rel,.05,1.)).astype(np.float32)

def prep(x,q,weight,res):
    # Same frequency support for observed data and rotated reference.
    k=(q>=1/250)&(q<=1/res)
    return fft.ifftn(fft.fftn(x)*k*weight).real.astype(np.float32)

def ref_bank(ref,mats,q,weight,res):
    low=filt(ref,q,1/250,1/res)
    return np.array([feat(prep(rotate(low,r.T),q,weight,res)) for r in mats],np.float32)

def align_set(cubes,seed,q,weight,mats,label,iterations=(100,80,65,55)):
    # Independent reference updates in each set; no access to the other half.
    ref=seed.copy()
    n=len(cubes)
    result=[]; offsets=np.zeros((n,3),int); rots=np.empty((n,3,3))
    # Work with original cubes every iteration to avoid accumulated interpolation.
    for it,res in enumerate(iterations):
        bank=ref_bank(ref,mats,q,weight,res)
        p=np.array([feat(prep(x,q,weight,res)) for x in cubes],np.float32)
        score=p@bank.T
        best=np.argmax(score,axis=1)
        vals=score[np.arange(n),best]
        # Cache rotated templates; translations evaluated in observation frame.
        ref_low=filt(ref,q,1/250,1/res)
        templates={}
        total=np.zeros((N,)*3,np.float64)
        total_hf=np.zeros_like(total)
        offsets[:]=0
        # Coarse integer translation search with an explicit small bound.
        # Correlation is normalized on a common spherical support.
        for i,k in enumerate(best):
            r=mats[k]
            if k not in templates:
                t=prep(rotate(ref_low,r.T),q,weight,res)
                templates[k]=(fft.fftn(t*support),t)
            tf,t=templates[k]
            x=prep(cubes[i],q,weight,res)
            cc=fft.ifftn(fft.fftn(x*support)*np.conj(tf)).real
            shifts=np.arange(-2,3) if it else np.arange(-1,2)
            loc=np.ix_(shifts%N,shifts%N,shifts%N)
            sub=cc[loc]
            zz=np.array([shifts[j] for j in np.unravel_index(sub.argmax(),sub.shape)])
            # Pull the particle center to the proposed offset, then rotate.
            # Raw cube is never replaced with the reference or filtered data.
            mat=P@r@P
            delta=N//2+zz-mat@np.full(3,N//2)
            a=affine_transform(cubes[i],mat,offset=delta,order=1,prefilter=False)
            total+=a
            rots[i]=r;offsets[i]=zz[::-1]
            if it==len(iterations)-1:
                hf=filt(cubes[i],q,1/45,1/36)
                total_hf+=affine_transform(hf,mat,offset=delta,order=1,prefilter=False)
        avg=(total/n).astype(np.float32)
        # Recenter the next template, with only a radial soft mask. No shape mask.
        ref=avg*support
        result.append(dict(iteration=it+1,fit_A=res,median_score=float(np.median(vals)),mean_shift_vox=float(np.linalg.norm(offsets,axis=1).mean())))
        print("REFINE",label,json.dumps(result[-1]),flush=True)
    return avg,(total_hf/n).astype(np.float32),rots.copy(),offsets.copy(),result

def corr(a,b,region=inside):
    return float(np.corrcoef(a[region],b[region])[0,1])

def fsc(a,b,q,apix):
    # Unmasked and soft-sphere FSC; not gold-standard resolution.
    A=fft.fftn(a);B=fft.fftn(b)
    sh=np.rint(q*N*apix).astype(int)
    rows=[]
    for i in range(1,N//2):
        m=sh==i
        den=np.sqrt((abs(A[m])**2).sum()*(abs(B[m])**2).sum())
        rows.append([N*apix/i,float(np.real((A[m]*B[m].conj()).sum())/max(den,1e-12))])
    return rows

def seed_ref(path,apix,q):
    with mrcfile.open(path,permissive=True) as f:
        v=np.array(f.data,dtype=np.float32);rp=float(f.voxel_size.x)
    v-=np.median(np.concatenate([v[0].ravel(),v[-1].ravel()]))
    if abs(np.percentile(v,1))>abs(np.percentile(v,99)):v=-v
    p=np.maximum(v-np.percentile(v,85),0)
    center=np.array([(np.indices(v.shape,sparse=True)[k]*p).sum()/p.sum() for k in range(3)])
    v=gaussian_filter(v,max(0,apix/rp*.45))
    v=affine_transform(v,np.eye(3)*apix/rp,offset=center-(apix/rp)*N//2,output_shape=(N,)*3,order=1,prefilter=False)
    return filt(v,q,0,1/100)

def random_seed(rng,q):
    # No molecular map: one spherical blob plus low-frequency random density.
    # Independent random seeds for both halves.
    noise=filt(rng.normal(size=(N,)*3).astype(np.float32),q,1/250,1/100)
    noise/=max(noise[inside].std(),1e-8)
    return (np.exp(-rad**2/(2*4.5**2))+.12*noise)*support

def register(a,b,q,mats):
    # Frame registration at <=100 A only. Never fit the held-out frequencies.
    target=feat(filt(a,q,1/250,1/100))
    low=filt(b,q,1/250,1/100)
    scores=[target@feat(rotate(low,r)) for r in mats]
    return mats[int(np.argmax(scores))]

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--reference",required=True)
    p.add_argument("--max-per-half",type=int,default=2000)
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter();rng=np.random.default_rng(42)
    url=portal_volume_url();path=out/"TS_028.mrc"
    subprocess.run(["curl","-fL","--retry","2","--max-time","360","-o",str(path),url],check=True)
    truth=load_truth(portal_truth(out)["TS_028"],out/"truth.csv")
    tree=cKDTree(truth);split=float(np.median(truth[:,0]))
    groups=[];control_groups=[];coords_groups=[]
    with mrcfile.mmap(path,mode="r",permissive=True) as f:
        vol=f.data;apix=float(f.voxel_size.x);shape=np.asarray(vol.shape[::-1])
        q,shell=setup(apix)
        eligible=truth[np.all((truth>=35)&(truth<shape-35),axis=1)]
        for side in (-1,1):
            # Leave a gap wider than the extraction box between halves.
            points=eligible[(eligible[:,0]-split)*side>36]
            points=points[rng.permutation(len(points))[:args.max_per_half]]
            controls=[];selected=[]
            for x in points:
                for _ in range(30):
                    d=rng.normal(size=3);d/=np.linalg.norm(d)
                    c=x+d*rng.uniform(24,42)
                    if np.all(c>=35) and np.all(c<shape-35) and (c[0]-split)*side>36 and tree.query(c)[0]>13:
                        controls.append(c);selected.append(x);break
            # One matched control per experimental particle, no rejection by score.
            x=np.rint(selected).astype(int);c=np.rint(controls).astype(int)
            assert len(x)>256
            def load(points):
                arr=[]
                for pt in points:
                    a,w=structural.aligned_crop(vol,pt,N)
                    assert np.all(w>.999)
                    arr.append((a-a.mean())/max(a.std(),1e-8))
                return np.asarray(arr,np.float32)
            groups.append(load(x));control_groups.append(load(c));coords_groups.append(x)
            print("HALF",side,len(x),flush=True)
    sign=1 if groups[0].mean(0)[rad<6].mean()>groups[0].mean(0)[(rad>10)&(rad<13)].mean() else -1
    for g in groups+control_groups:g*=sign
    # Reliability estimated separately from each half's controls.
    weights=[empirical_weight(c,q,shell) for c in control_groups]
    mats=orientation_grid()
    seed=seed_ref(args.reference,apix,q)
    seeded=[];controls=[];abinitio=[]
    for i in range(2):
        seeded.append(align_set(groups[i],seed,q,weights[i],mats,f"seeded-{i+1}"))
        controls.append(align_set(control_groups[i],seed,q,weights[i],mats,f"control-{i+1}"))
        abinitio.append(align_set(groups[i],random_seed(np.random.default_rng(100+i),q),q,weights[i],mats,f"random-{i+1}"))
        # Preserve half results immediately for reproducibility.
        for name,result in (("seeded",seeded[-1]),("control",controls[-1]),("random",abinitio[-1])):
            write_mrc(out/f"{name}_half{i+1}.mrc",result[0],apix)
            write_mrc(out/f"{name}_heldout{i+1}.mrc",result[1],apix)
            np.savez(out/f"{name}_half{i+1}_orientations.npz",rot=result[2],offset_xyz=result[3])
    # Register independent half maps and random-start maps at <=100 A only.
    a,b=seeded
    r=register(a[0],b[0],q,mats)
    b0,bh=rotate(b[0],r),rotate(b[1],r)
    avg=(a[0]+b0)/2;hf=(a[1]+bh)/2
    cr=register(controls[0][0],controls[1][0],q,mats)
    ctrl=(controls[0][0]+rotate(controls[1][0],cr))/2
    ctrlhf=(controls[0][1]+rotate(controls[1][1],cr))/2
    random_aligned=[]
    for z in abinitio:
        rr=register(avg,z[0],q,mats)
        random_aligned.append((rotate(z[0],rr),rotate(z[1],rr)))
    rnd=(random_aligned[0][0]+random_aligned[1][0])/2
    unaligned=sum(g.mean(0) for g in groups)/2
    maps={"seed_100A":seed,"unaligned":unaligned,"refined":avg,"half1":a[0],"half2":b0,
          "control":ctrl,"random_start":rnd,"random_half1":random_aligned[0][0],
          "random_half2":random_aligned[1][0],"heldout":hf,"heldout_control":ctrlhf}
    for name,v in maps.items():write_mrc(out/(name+".mrc"),v,apix)
    # Only frequencies beyond seed cutoff: test whether new structure emerges.
    def band(a,b,lo,hi):return corr(filt(a,q,lo,hi),filt(b,q,lo,hi))
    report=dict(dataset="EMPIAR-10988 TS_028",particles_per_half=[len(g) for g in groups],
      controls_per_half=[len(g) for g in control_groups],voxel_A=apix,initial_seed_A=100,
      final_fit_A=55,heldout_A=[36,45],half_split_x=split,half_gap_vox=72,
      seeded_half_corr=corr(a[0],b0),seeded_half_new_band_corr=band(a[0],b0,1/95,1/55),
      seeded_half_heldout_corr=corr(a[1],bh),
      control_half_new_band_corr=band(controls[0][0],rotate(controls[1][0],cr),1/95,1/55),
      control_half_heldout_corr=corr(controls[0][1],rotate(controls[1][1],cr)),
      random_half_new_band_corr=band(random_aligned[0][0],random_aligned[1][0],1/95,1/55),
      random_half_heldout_corr=corr(random_aligned[0][1],random_aligned[1][1]),
      random_vs_seeded_new_band_corr=band(rnd,avg,1/95,1/55),
      random_vs_seeded_heldout_corr=corr((random_aligned[0][1]+random_aligned[1][1])/2,hf),
      seeded_fsc=fsc(a[0],b0,q,apix),control_fsc=fsc(controls[0][0],rotate(controls[1][0],cr),q,apix),
      elapsed_seconds=time.perf_counter()-t0,
      notes="Empirical directional support weighting, not a tilt-derived wedge. Shared seed and low-frequency global registration. No CTF correction. FSC diagnostic only.")
    print("BIAS CONTROL RESULT "+json.dumps(report),flush=True)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    fig=Figure(figsize=(9,12),facecolor="white");FigureCanvasAgg(fig)
    fig.suptitle("Experimental ribosome refinement | independent halves and controls",fontsize=13)
    rows=[("100 A seed",seed),("Unaligned",unaligned),("Refined",avg),("Half 1",a[0]),("Half 2",b0),("Offset control",ctrl),("Random starts",rnd)]
    lim=float(np.percentile(np.abs(gaussian_filter(avg,.6)[inside]),98))
    for i,(name,v) in enumerate(rows):
        v=gaussian_filter(v,.6)
        vl=float(np.percentile(np.abs(v[inside]),98)) if i==0 else lim
        for j,s in enumerate((v[N//2],v[:,N//2,:],v[:,:,N//2])):
            ax=fig.add_subplot(len(rows),3,i*3+j+1);ax.imshow(s,cmap="gray",vmin=-vl,vmax=vl)
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(("XY","XZ","YZ")[j])
            if j==0:ax.set_ylabel(name,fontsize=9)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(out/"bias_comparison.png",dpi=150)
    fig=Figure(figsize=(7,4),facecolor="white");FigureCanvasAgg(fig);ax=fig.add_subplot(111)
    for key,label in (("seeded_fsc","Seeded halves"),("control_fsc","Offset controls")):
        d=np.asarray(report[key]);ax.plot(1/d[:,0],d[:,1],marker="o",label=label)
    ax.axvline(1/100,ls="--",color="gray",label="Seed cutoff")
    ax.axvline(1/55,ls=":",color="gray",label="Alignment cutoff")
    ax.set_xlabel("Spatial frequency (1/A)");ax.set_ylabel("Unmasked half-map FSC");ax.legend();ax.set_ylim(-.3,1.05)
    fig.tight_layout();fig.savefig(out/"fsc_diagnostic.png",dpi=150)
if __name__=="__main__":main()
