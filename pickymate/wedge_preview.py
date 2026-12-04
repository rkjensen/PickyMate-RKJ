"""Experimental Fourier geometry for reconstructed subtomogram previews.

R maps reference XYZ to observed XYZ. Tilt-axis azimuth is measured from
+Y toward +X in the OBSERVED volume (not raw detector coordinates).
Transfer is a discrete central-slice approximation, not reconstruction CTF.
Use known tilt lists and a validated reconstruction-axis convention.
"""
import numpy as np
from scipy import fft
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation
P=np.eye(3)[::-1]

def grid(n):
    f=fft.fftfreq(n)
    z,y,x=np.meshgrid(f,f,f,indexing="ij")
    return np.stack([x,y,z],axis=-1)

def transfer(n,angles,axis_deg=0,rotation=None,width=.75,defocus_A=None,voltage_kV=300,cs_mm=2.7):
    angles=np.asarray(angles,float)
    if n<8 or angles.ndim!=1 or not len(angles) or not np.isfinite(angles).all() or np.max(abs(angles))>90:
        raise ValueError("Invalid tilt list or grid.")
    if not np.isfinite(axis_deg) or width<=0:raise ValueError("Invalid axis/width.")
    k=grid(n)
    if rotation is not None:k=k@np.asarray(rotation).T
    az=np.deg2rad(axis_deg)
    axis=np.array([np.sin(az),np.cos(az),0.])
    normals=Rotation.from_rotvec(np.deg2rad(angles)[:,None]*axis).apply([0,0,1.])
    # Union of planes with a smooth finite-grid interpolation footprint.
    distance=np.min(abs(k@normals.T),axis=-1)
    w=np.clip(1-distance/(width/n),0,1)
    w[np.linalg.norm(k,axis=-1)>.5]=0
    # Symmetrize explicitly (Nyquist planes have no separate +Nyquist index).
    ix=np.ix_(*[(-np.arange(n))%n]*3)
    return ((w+w[ix])/2).astype(np.float32)

def ctf(n,apix,defocus_A,voltage_kV=300.,cs_mm=2.7,amp=.07):
    """Illustrative isotropic CTF, not local per-tilt CTF reconstruction."""
    if min(apix,voltage_kV,defocus_A)<=0 or cs_mm<0 or not 0<=amp<1:raise ValueError("Invalid CTF parameters")
    V=voltage_kV*1000
    lam=12.2639/np.sqrt(V*(1+0.97845e-6*V))
    s2=np.sum(grid(n)**2,axis=-1)/apix**2
    chi=np.pi*lam*defocus_A*s2-.5*np.pi*(cs_mm*1e7)*lam**3*s2**2
    return (-np.sqrt(1-amp**2)*np.sin(chi)-amp*np.cos(chi)).astype(np.float32)

def rotate(v,R):
    n=v.shape[0];mat=P@R@P
    return affine_transform(v,mat,offset=n//2-mat@np.full(3,n//2),order=1,prefilter=False).astype(np.float32)

def forward(ref,R,H):
    return fft.ifftn(fft.fftn(rotate(ref,R.T))*H).real.astype(np.float32)

def bank(ref,rotations,H,cutoff=.25):
    n=ref.shape[0];freq=np.linalg.norm(grid(n),axis=-1)
    # Restrict observed and predicted frequencies identically.
    band=(freq>0)&(freq<=cutoff)
    spectra=[]
    for R in rotations:
        t=fft.fftn(rotate(ref,R.T))*H*band
        t/=max(np.sqrt(np.sum(abs(t)**2)),1e-8)
        spectra.append(t.astype(np.complex64))
    return np.asarray(spectra),band

def search(cube,spectra,band,rotations,max_shift=2,batch=32):
    """Joint coarse rotation and bounded integer translation in observed frame.
    Shift is XYZ displacement of true center from extraction center.
    """
    n=cube.shape[0]
    x=fft.fftn(cube)*band
    norm=max(np.sqrt(np.sum(abs(x)**2)),1e-8)
    sh=np.arange(-max_shift,max_shift+1);ix=sh%n
    best=(-np.inf,None,None)
    for i in range(0,len(spectra),batch):
        c=fft.ifftn(x[None]*spectra[i:i+batch].conj(),axes=(-3,-2,-1)).real
        sub=c[:,ix][:,:,ix][:,:,:,ix]
        k,z,y,xx=np.unravel_index(sub.argmax(),sub.shape)
        v=float(sub[k,z,y,xx]*n**3/norm)
        if v>best[0]:best=(v,i+k,np.array([sh[xx],sh[y],sh[z]]))
    return rotations[best[1]],best[2],best[0]

def weighted_average(cubes,rotations,shifts,angles,axis_deg=0,apix=None,defocus_A=None,ridge=.03):
    """Approximate normal-equation estimate in common reference coordinates.
    Assumes full interior cubes, periodic Fourier support and known transfer.
    Rotating sampled density interpolates it; not an exact tilt-space solver.
    """
    if not len(cubes) or len(cubes)!=len(rotations) or len(cubes)!=len(shifts):raise ValueError("Incompatible poses")
    n=cubes[0].shape[0];num=np.zeros((n,)*3,complex);den=np.zeros((n,)*3,float);plain=np.zeros_like(den)
    for x,R,d in zip(cubes,rotations,shifts):
        mat=P@R@P
        a=affine_transform(x,mat,offset=n//2+np.asarray(d)[::-1]-mat@np.full(3,n//2),order=1,prefilter=False)
        H=transfer(n,angles,axis_deg,R)
        if defocus_A is not None:H*=ctf(n,apix,defocus_A)
        num+=fft.fftn(a)*H;den+=H*H;plain+=a
    # Ridge scales with number of particles; unsupported values stay zero.
    f=np.divide(num,den+ridge*len(cubes),out=np.zeros_like(num),where=den>1e-8)
    return fft.ifftn(f).real.astype(np.float32),(plain/len(cubes)).astype(np.float32),den.astype(np.float32)
