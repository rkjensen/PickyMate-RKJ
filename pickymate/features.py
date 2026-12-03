"""Offline contextual features; coordinates are XYZ voxels, volumes ZYX.

Mask must be a binary membrane segmentation registered to the display MRC.
Axes, if supplied, are unit-vector directions in the SAME XYZ frame, not
Euler angles. Absolute dot products avoid assuming membrane sidedness.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from . import metadata, relion


def read_records(directory):
    rows = []
    for name in metadata.discover_classes(directory):
        rows.extend(dict(r, set=name) for r in metadata.load_class_records(directory, name))
    if any(r["uid"] is None for r in rows):
        raise ValueError("Open/save this working directory first to assign stable UIDs.")
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate UIDs in working directory.")
    return rows


def context_features(volume, xyz, apix, radius=5, mask=None, axes=None):
    if radius < 1 or not np.isfinite(apix) or apix <= 0:
        raise ValueError("Positive radius and voxel size required.")
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite Nx3 XYZ coordinates.")
    points = np.rint(xyz[:, ::-1]).astype(int)
    shape = np.asarray(volume.shape)
    if volume.ndim != 3 or np.any(points < 0) or np.any(points >= shape):
        raise ValueError("Particle outside 3D tomogram.")
    result = {}
    local = np.full((len(points), 3), np.nan)
    for i, p in enumerate(points):
        lo, hi = p-radius, p+radius+1
        if np.any(lo < 0) or np.any(hi > shape):
            continue  # no zero-padded edge artefacts in the quality measures
        cube = np.asarray(volume[tuple(slice(a,b) for a,b in zip(lo,hi))], dtype=np.float32)
        if np.isfinite(cube).all():
            local[i] = [cube.mean(), cube.std(), np.mean([np.mean(np.diff(cube,axis=d)**2) for d in range(3)])]
    for j,key in enumerate(("local_mean", "local_std", "local_gradient_energy")):
        result[key] = local[:,j]
    if len(points) > 1:
        result["nearest_particle_A"] = cKDTree(xyz).query(xyz,k=2)[0][:,1]*apix
    if mask is not None:
        if mask.shape != volume.shape or not np.any(mask):
            raise ValueError("Membrane mask must be nonempty and registered to the tomogram.")
        boundary = mask & ~ndimage.binary_erosion(mask)
        surface = np.argwhere(boundary)
        dist, idx = cKDTree(surface).query(xyz[:,::-1])
        result["membrane_distance_A"] = dist*apix
        if axes is not None:
            axes = np.asarray(axes,dtype=float)
            if axes.shape != xyz.shape:
                raise ValueError("Particle axis table must match particle rows.")
            alignment = np.full(len(points),np.nan)
            # Local PCA of boundary points gives an unoriented surface normal.
            tree = cKDTree(surface)
            for i, j in enumerate(idx):
                patch = surface[tree.query_ball_point(surface[j],r=4.)]
                if len(patch) < 6 or not np.isfinite(axes[i]).all():
                    continue
                vals, vecs = np.linalg.eigh(np.cov(patch.T))
                norm = np.linalg.norm(axes[i])
                if norm > 0 and vals[1] > 1e-8 and vals[0] < .6*vals[1]:
                    alignment[i] = abs(np.dot(vecs[:,0][::-1],axes[i]/norm))
            result["membrane_axis_abs_cos"] = alignment
    return pd.DataFrame(result)


def prepare(directory, tomogram, output=None, mask_path=None, axes_path=None, apix=None, radius=5, score_column=None):
    import mrcfile
    records = read_records(directory)
    if not records:
        raise ValueError("No particles to describe.")
    ids = pd.DataFrame(records)[["uid","x","y","z"]]
    coords = ids[["x","y","z"]].to_numpy()
    axes = None
    if axes_path:
        tab = pd.read_csv(axes_path).set_index("uid",verify_integrity=True)
        axes = tab.reindex(ids.uid)[["axis_x","axis_y","axis_z"]].to_numpy()
        if not mask_path:
            raise ValueError("Particle axes require a membrane mask.")
    with mrcfile.mmap(tomogram,mode="r") as mrc:
        a = float(apix if apix is not None else mrc.voxel_size.x)
        if apix is None and not np.allclose([mrc.voxel_size.y,mrc.voxel_size.z],a):
            raise ValueError("Anisotropic voxel sizes are unsupported.")
        if mask_path:
            with mrcfile.mmap(mask_path,mode="r") as mask:
                if not np.allclose([mask.voxel_size.x,mask.voxel_size.y,mask.voxel_size.z],a):
                    raise ValueError("Membrane mask voxel size must match the tomogram.")
                if not np.all(np.isin(mask.data,[0,1])):
                    raise ValueError("Mask must contain only 0 and 1.")
                f = context_features(mrc.data,coords,a,radius,mask.data.astype(bool),axes)
        else:
            f = context_features(mrc.data,coords,a,radius)
    if score_column:
        if score_column == "score":
            raise ValueError("Specify the original STAR column, not the changing PickyMate rank score.")
        originals = relion.source_rows(directory,records)
        f["template_score"] = [pd.to_numeric(originals.get(u,{}).get(score_column),errors="coerce") for u in ids.uid]
        if f["template_score"].isna().all():
            raise ValueError(f"No original metadata values found for {score_column}.")
    out = Path(output or Path(directory)/".rkj_features.csv")
    pd.concat([ids,f],axis=1).to_csv(out,index=False)
    return out


def load_features(directory, records, columns):
    if not columns:
        return np.empty((len(records),0))
    path = Path(directory)/".rkj_features.csv"
    f = pd.read_csv(path).set_index("uid",verify_integrity=True)
    aligned = f.reindex([r["uid"] for r in records])
    if not set(columns).issubset(f.columns):
        raise ValueError(f"{path}: missing requested feature columns.")
    current = np.asarray([[r[a] for a in "xyz"] for r in records])
    if not np.array_equal(aligned[["x","y","z"]].to_numpy(),current):
        raise ValueError(f"{path}: missing or moved particles; regenerate features.")
    return aligned[columns].to_numpy(dtype=float)
