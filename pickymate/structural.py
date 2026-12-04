"""Preview-level structural operations. Arrays ZYX, coordinates XYZ.

Rotation matrices map reference XYZ vectors into observed tomogram XYZ.
RELION convention option uses the transpose of active intrinsic ZYZ;
explicit alternative is available for validation against an asymmetric marker.
These previews are not CTF/dose-corrected reconstructions.
"""
import numpy as np
from scipy.ndimage import affine_transform, shift
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

P = np.eye(3)[::-1]

def rotation(angles, convention="relion"):
    r = Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix()
    if convention == "relion": return r.T
    if convention == "active": return r
    raise ValueError("Unknown angle convention.")

def aligned_crop(volume, xyz, size, matrix=None):
    if not 4 <= size <= 192:
        raise ValueError("Preview box must be 4–192 voxels.")
    xyz=np.asarray(xyz,float)
    if xyz.shape!=(3,) or not np.isfinite(xyz).all():
        raise ValueError("Invalid particle coordinates.")
    r=np.eye(3) if matrix is None else np.asarray(matrix,float)
    if r.shape!=(3,3) or not np.allclose(r.T@r,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(r),1):
        raise ValueError("Expected proper rotation matrix.")
    # Extract a padded crop sufficient for rotated corners, then interpolate
    # directly at the exact requested center. Validity is tracked separately.
    half=int(np.ceil(np.sqrt(3)*size/2))+2
    center=np.rint(xyz[::-1]).astype(int)
    lo=center-half; hi=center+half+1
    shape=np.asarray(volume.shape)
    low=np.maximum(lo,0); high=np.minimum(hi,shape)
    if np.any(high<=low): raise ValueError("Particle outside volume.")
    crop=np.asarray(volume[tuple(slice(a,b) for a,b in zip(low,high))],dtype=np.float32)
    finite=np.isfinite(crop)
    crop=np.where(finite,crop,0)
    mat=P@r@P
    offset=xyz[::-1]-low-mat@np.full(3,size//2)
    opts=dict(matrix=mat,offset=offset,output_shape=(size,)*3,order=1,mode="constant",cval=0,prefilter=False)
    data=affine_transform(crop,**opts)
    support=affine_transform(finite.astype(np.float32),**opts)
    return data,support

def average(volume, coords, size, matrices=None, normalize=False, cancel=None, progress=None):
    if not len(coords): raise ValueError("No particles selected.")
    if matrices is not None and len(matrices)!=len(coords): raise ValueError("Rotation count mismatch.")
    total=np.zeros((size,)*3,np.float64); weight=np.zeros_like(total)
    for i,xyz in enumerate(coords):
        if cancel is not None and cancel(): raise InterruptedError("Cancelled")
        a,w=aligned_crop(volume,xyz,size,None if matrices is None else matrices[i])
        if normalize:
            v=a[w>.999]
            if not len(v) or v.std()<=1e-8: continue
            a=(a-v.mean())/v.std()
        valid=w>.999
        total+=np.where(valid,a,0); weight+=valid
        if progress: progress(i+1)
    if not weight.any(): raise ValueError("No valid particle voxels.")
    return np.divide(total,weight,out=np.zeros_like(total),where=weight>0).astype(np.float32),weight.astype(np.float32)

def duplicate_candidates(coords, radius, scores=None, matrices=None, max_angle=None):
    """Greedy nonmaximum suppression; retained neighbors suppress candidates.
    Scores higher=better; stable input order breaks ties. No transitive chains.
    """
    xyz=np.asarray(coords,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all() or radius<=0:
        raise ValueError("Finite XYZ and positive radius required.")
    s=np.zeros(len(xyz)) if scores is None else np.asarray(scores,float)
    if s.shape!=(len(xyz),) or not np.isfinite(s).all(): raise ValueError("Invalid duplicate scores.")
    if max_angle is not None and (matrices is None or len(matrices)!=len(xyz) or not 0<=max_angle<=180):
        raise ValueError("Orientations and angle threshold required.")
    tree=cKDTree(xyz); removed=set(); keep=[]; retained=set()
    for i in np.argsort(-s,kind="stable"):
        if i in removed: continue
        keep.append(int(i)); retained.add(int(i))
        for j in tree.query_ball_point(xyz[i],radius):
            if j==i or j in removed or j in retained: continue
            if max_angle is not None:
                angle=np.degrees(Rotation.from_matrix(matrices[i].T@matrices[j]).magnitude())
                if angle>max_angle: continue
            removed.add(j)
    return np.asarray(keep,int),np.asarray(sorted(removed),int)

def recenter_suggestion(cube, reference, max_shift=4):
    """Bounded real-space normalized correlation, no coordinate mutation."""
    a,b=np.asarray(cube,np.float32),np.asarray(reference,np.float32)
    if a.shape!=b.shape or a.ndim!=3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Matching finite 3D cubes required.")
    if not 0<=max_shift<=min(a.shape)//4: raise ValueError("Invalid shift search.")
    from scipy.signal import correlate
    core=tuple(slice(max_shift,n-max_shift) for n in a.shape)
    t=b[core]; t=t-t.mean(); norm=np.linalg.norm(t)
    if norm<=1e-8: raise ValueError("Constant reference.")
    corr=correlate(a,t,mode="valid",method="fft")
    from scipy.ndimage import uniform_filter
    # Evaluate exact normalized correlation at the small candidate shifts.
    best=(-np.inf,None)
    for ix in np.ndindex(corr.shape):
        patch=a[tuple(slice(i,i+n) for i,n in zip(ix,t.shape))]
        denom=np.linalg.norm(patch-patch.mean())*norm
        val=float(corr[ix]/denom) if denom>1e-8 else -np.inf
        if val>best[0]: best=(val,np.array(ix)-max_shift)
    if best[1] is None: raise ValueError("No nonconstant candidate.")
    return best[1][::-1],best[0]


def mask_slice(mask, axis, loc):
    """Match Volume.slab_projection's central-plane orientation."""
    i=int(round(loc))
    if axis=="z":return mask[i,:,:]
    if axis=="y":return mask[:,i,:]
    if axis=="x":return mask[:,:,i].T
    raise ValueError("Invalid slice axis.")


def fourier_average(cubes, weights):
    """Weighted Fourier mean of already aligned cubes with explicit weights.

    Each weight is a full unshifted FFT grid in the SAME reference frame as
    its cube, nonnegative, finite and Hermitian symmetric. No wedge or CTF
    inference is done here. Zero support is set to zero.
    """
    if not len(cubes) or len(cubes)!=len(weights):raise ValueError("Matching cubes and weights required.")
    shape=np.shape(cubes[0])
    if len(shape)!=3:raise ValueError("3D cubes required.")
    num=np.zeros(shape,complex);den=np.zeros(shape,float)
    ix=np.ix_(*[(-np.arange(n))%n for n in shape])
    for cube,w in zip(cubes,weights):
        cube,w=np.asarray(cube,float),np.asarray(w,float)
        if cube.shape!=shape or w.shape!=shape or not np.isfinite(cube).all() or not np.isfinite(w).all() or np.any(w<0):
            raise ValueError("Matching finite cubes and nonnegative Fourier weights required.")
        if not np.allclose(w,w[ix]):raise ValueError("Fourier weights must be Hermitian symmetric.")
        num+=np.fft.fftn(cube)*w;den+=w
    spectrum=np.divide(num,den,out=np.zeros_like(num),where=den>0)
    return np.fft.ifftn(spectrum).real.astype(np.float32),den.astype(np.float32)
