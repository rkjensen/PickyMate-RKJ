"""RELION STAR import and lossless-metadata subset export.

The original STAR document is copied into a hidden directory. Stable
PickyMate UIDs map to original particle row numbers, not coordinates.
Exports retain all original columns and auxiliary blocks; they filter
rows only, rather than baking display shifts into the original metadata.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import numpy as np
import starfile

XYZ = "XYZ"
CENTERED = ["rlnCenteredCoordinate" + a + "Angst" for a in XYZ]
LEGACY = ["rlnCoordinate" + a for a in XYZ]
ORIGIN_A = ["rlnOrigin" + a + "Angst" for a in XYZ]
ORIGIN_P = ["rlnOrigin" + a for a in XYZ]


@dataclass
class StarImport:
    source: Path
    digest: str
    block: str
    rows: list
    coordinates: np.ndarray


def _read(path):
    blocks = starfile.read(path, always_dict=True, parse_as_string=["rlnTomoName"])
    candidates = [(k, v) for k, v in blocks.items() if hasattr(v, "columns")
                  and (set(CENTERED).issubset(v.columns) or set(LEGACY).issubset(v.columns))]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one STAR particle table with XYZ coordinates.")
    return blocks, *candidates[0]


def _digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_particles(path, tomo_name, shape, display_apix, coordinate_apix=None, apply_shifts=True):
    path = Path(path).resolve()
    digest = _digest(path)
    _, block, table = _read(path)
    if _digest(path) != digest:
        raise ValueError("STAR file changed while reading.")
    shape = np.asarray(shape, dtype=float)
    a = float(display_apix)
    ca = float(coordinate_apix if coordinate_apix is not None else a)
    if not np.isfinite([a, ca]).all() or min(a, ca) <= 0 or shape.shape != (3,) or np.any(shape <= 1):
        raise ValueError("Valid voxel size and three-dimensional tomogram shape required.")
    if "rlnTomoName" in table:
        names = table["rlnTomoName"].astype(str)
        matches = names == tomo_name
        if not matches.any():
            available = ", ".join(names.unique()[:8])
            raise ValueError(f"No STAR rows match tomogram {tomo_name!r}; available: {available}. Rename or subset explicitly.")
        selected = np.flatnonzero(matches.to_numpy())
    else:
        selected = np.arange(len(table))
    if not len(selected):
        raise ValueError("No matching particle rows.")
    rows = table.iloc[selected]
    centered = set(CENTERED).issubset(rows.columns)
    if centered:
        coords = rows[CENTERED].to_numpy(dtype=float) / a + shape / 2
    else:
        coords = rows[LEGACY].to_numpy(dtype=float) * ca / a
    if apply_shifts:
        if set(ORIGIN_A).issubset(rows.columns):
            coords -= rows[ORIGIN_A].to_numpy(dtype=float) / a
        elif any(k in rows.columns for k in ORIGIN_A):
            raise ValueError("Incomplete Angstrom origin-shift columns.")
        elif set(ORIGIN_P).issubset(rows.columns):
            coords -= rows[ORIGIN_P].to_numpy(dtype=float) * ca / a
        elif any(k in rows.columns for k in ORIGIN_P):
            raise ValueError("Incomplete pixel origin-shift columns.")
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite STAR coordinates or shifts.")
    rounded = np.rint(coords)
    # Upstream clips to [1, shape-1]. Refuse rather than corrupt coordinates.
    if np.any(rounded < 1) or np.any(rounded >= shape):
        raise ValueError("STAR coordinates outside supported tomogram bounds. Check binning, origin shifts and coordinate conventions.")
    return StarImport(path, digest, block, selected.tolist(), coords)


def _root(working_dir):
    root = Path(working_dir) / ".relion"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _mapping(root):
    path = root / "uid_rows.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _atomic_json(path, value):
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def record_import(working_dir, star, particles):
    if len(particles) != len(star.rows):
        raise ValueError("Particle count changed during import.")
    root = _root(working_dir)
    target = root / (star.digest + ".star")
    if _digest(star.source) != star.digest:
        raise ValueError("Original STAR changed since import.")
    if not target.exists():
        shutil.copyfile(star.source, target)
    if _digest(target) != star.digest:
        raise ValueError("STAR snapshot failed integrity check.")
    mapping = _mapping(root)
    for p, row in zip(particles, star.rows):
        mapping[str(p.uid)] = {"digest": star.digest, "block": star.block,
                               "row": row, "xyz": [p.x, p.y, p.z]}
    _atomic_json(root / "uid_rows.json", mapping)


def export_particles(working_dir, particles, path):
    root = _root(working_dir)
    mapping = _mapping(root)
    if not particles:
        raise ValueError("No confirmed particles to export.")
    refs = []
    for p in particles:
        ref = mapping.get(str(p.uid))
        if ref is None or ref["xyz"] != [p.x, p.y, p.z]:
            raise ValueError("Confirmed set includes manual, moved or unmapped particles. Metadata cannot be reconstructed safely.")
        refs.append(ref)
    sources = {(r["digest"], r["block"]) for r in refs}
    if len(sources) != 1:
        raise ValueError("Export requires a single original STAR source per confirmed set.")
    digest, block = sources.pop()
    source = root / (digest + ".star")
    if _digest(source) != digest:
        raise ValueError("Original STAR snapshot is corrupted.")
    blocks, particle_block, table = _read(source)
    if particle_block != block:
        raise ValueError("STAR particle block changed.")
    indices = sorted({r["row"] for r in refs})
    if len(indices) != len(refs):
        raise ValueError("Duplicate original STAR rows in confirmed set.")
    blocks[block] = table.iloc[indices].copy()
    output = Path(path).resolve()
    if output == source.resolve():
        raise ValueError("Cannot overwrite the original STAR snapshot.")
    starfile.write(blocks, output, overwrite=True)
    return len(indices)


def reserved_uid(working_dir):
    """Do not recycle deleted/archived STAR UIDs after a restart."""
    return max(map(int, _mapping(Path(working_dir) / ".relion")), default=-1)


def source_rows(working_dir, records):
    """Return original row references for unchanged particles, keyed by UID."""
    root = Path(working_dir) / ".relion"
    mapping = _mapping(root)
    cache = {}
    out = {}
    for rec in records:
        uid = rec.get("uid")
        ref = mapping.get(str(uid))
        if not ref or ref["xyz"] != [rec[a] for a in "xyz"]:
            continue
        key = (ref["digest"], ref["block"])
        if key not in cache:
            path = root / (key[0] + ".star")
            if _digest(path) != key[0]:
                raise ValueError("Original STAR snapshot is corrupted.")
            blocks, block, table = _read(path)
            if block != key[1]:
                raise ValueError("STAR block mismatch.")
            cache[key] = table
        out[uid] = cache[key].iloc[ref["row"]].to_dict()
    return out


def export_dataset(working_dirs, destination, class_sets=None, separate_classes=False):
    """Export reviewed sets across tomograms. Never merge incompatible STAR sources.

    class_sets maps set names to explicit positive RELION class numbers.
    None exports Confirmed without changing the original class metadata.
    One output per source digest (and class when separate_classes=True).
    Validate every selected record before writing any file.
    """
    from . import metadata
    if class_sets is not None:
        if not class_sets or any(not isinstance(n, int) or n < 1 for n in class_sets.values()):
            raise ValueError("Assign positive integer RELION class numbers.")
        if "Recycle Bin" in class_sets:
            raise ValueError("Recycle Bin cannot be exported as a reviewed class.")
    sets = class_sets if class_sets is not None else {"Confirmed": None}
    if separate_classes and class_sets is None:
        raise ValueError("Separate classes require explicit set-to-class mapping.")
    groups, seen, snapshots = {}, set(), {}
    exported_sets = set()
    for working_dir in working_dirs:
        root = Path(working_dir) / ".relion"
        mapping = _mapping(root)
        available = set(metadata.discover_classes(working_dir))
        for name, cls in sets.items():
            if name not in available:
                continue
            for rec in metadata.load_class_records(working_dir, name):
                exported_sets.add(name)
                ref = mapping.get(str(rec["uid"]))
                if ref is None or ref["xyz"] != [rec[a] for a in "xyz"]:
                    raise ValueError(f"{working_dir}: set {name!r} contains a manual, moved or unmapped particle (UID {rec['uid']}).")
                key = (ref["digest"], ref["block"])
                identity = (*key, ref["row"])
                if identity in seen:
                    raise ValueError("Duplicate original STAR row across selected sets/tomograms.")
                seen.add(identity)
                path = root / (key[0] + ".star")
                if key not in snapshots:
                    if _digest(path) != key[0]:
                        raise ValueError("Original STAR snapshot is corrupted.")
                    blocks, block, table = _read(path)
                    if block != key[1]:
                        raise ValueError("STAR block mismatch.")
                    snapshots[key] = (blocks, table)
                groups.setdefault((*key, cls if separate_classes else None), []).append((ref["row"], cls))
    if not groups:
        raise ValueError("No matching reviewed particles.")
    missing = set(sets) - exported_sets
    if missing:
        raise ValueError("No particles in requested sets: " + ", ".join(sorted(missing)))
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    outputs = []
    for (digest, block, split), refs in sorted(groups.items(), key=lambda item: str(item[0])):
        blocks, table = snapshots[(digest, block)]
        refs.sort()
        rows = table.iloc[[i for i, _ in refs]].copy()
        if class_sets is not None:
            rows["rlnClassNumber"] = [c for _, c in refs]
        doc = dict(blocks, **{block: rows})
        filename = "particles_" + digest[:16] + (f"_class{split}" if split is not None else "") + ".star"
        output = dest / filename
        if output.exists():
            raise ValueError(f"Refusing to overwrite {output}; choose an empty output folder.")
        outputs.append((output, doc, len(rows)))
    # Stage all files before publishing any output.
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for output, doc, _ in outputs:
            starfile.write(doc, Path(tmp) / output.name)
        for output, _, _ in outputs:
            # exclusive link avoids accidentally replacing a concurrent export
            os.link(Path(tmp) / output.name, output)
    return [(str(p), n) for p, _, n in outputs]
