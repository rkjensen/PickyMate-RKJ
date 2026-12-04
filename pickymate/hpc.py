"""Prepare reproducible SLURM array embedding jobs using upstream scripts.

No submission happens here. Run the generated submit.sh on the cluster.
Input CSV: tomogram,picks[,embedding_volume,working_dir,apix,
star_coordinate_apix,star_ignore_shifts]. All paths are manifest-relative.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import shlex
import shutil
import sys
import numpy as np
import mrcfile
from . import metadata, relion, coordinates


def _positive(value, default):
    x = float(value) if value else float(default)
    if not np.isfinite(x) or x <= 0:
        raise ValueError("Voxel size must be finite and positive.")
    return x


def prepare(manifest, destination, method, model, model_python, repo_root,
            partition=None, account=None, gpu="gpu:1", cpus=4, memory="32G",
            walltime="02:00:00", parallel=4, batch_size=None):
    if method not in ("tomotwin","cryosiam"):
        raise ValueError("Choose tomotwin or cryosiam.")
    if min(cpus,parallel) < 1 or (batch_size is not None and batch_size<1):
        raise ValueError("Positive CPU, concurrency and batch size required.")
    source = Path(manifest).resolve()
    dest = Path(destination).resolve()
    if dest.exists():
        raise ValueError("Choose a new job-plan directory (will not overwrite).")
    model = Path(model).resolve()
    # Keep the environment interpreter symlink: resolving it can escape a venv.
    model_python = Path(os.path.abspath(os.path.expanduser(str(model_python))))
    script = Path(repo_root).resolve()/"tools"/(method+"_embed_picks.py")
    runner_source = Path(__file__).with_name("hpc_runner.py")
    for p in (model,model_python,script):
        if not p.is_file(): raise ValueError(f"Missing file: {p}")
    with source.open(newline="") as f:
        rows=list(csv.DictReader(f))
    if not rows: raise ValueError("No jobs in input manifest.")
    def resolve(row,key,required=True):
        val=(row.get(key) or "").strip()
        if not val:
            if required: raise ValueError(f"Missing {key}.")
            return None
        return (source.parent/val).resolve()
    jobs=[]; session=[]; seen=set(); workdirs=set()
    dest.mkdir(parents=True)
    (dest/"inputs").mkdir(); (dest/"outputs").mkdir(); (dest/"logs").mkdir()
    try:
        for i,row in enumerate(rows):
            tomo=resolve(row,"tomogram"); picks=resolve(row,"picks")
            emb_volume=resolve(row,"embedding_volume",False) or tomo
            if method=="cryosiam" and not row.get("embedding_volume"):
                raise ValueError("CryoSIAM requires explicit embedding_volume (denoised tomogram).")
            name=metadata.base_name(str(tomo))
            if name in seen: raise ValueError(f"Duplicate tomogram basename {name}.")
            seen.add(name)
            with mrcfile.mmap(tomo,mode="r") as a, mrcfile.mmap(emb_volume,mode="r") as b:
                if a.data.ndim!=3 or a.data.shape!=b.data.shape:
                    raise ValueError(f"{name}: embedding volume must match tomogram shape.")
                apix=_positive(row.get("apix"),a.voxel_size.x)
                if not row.get("apix") and not np.allclose([a.voxel_size.y,a.voxel_size.z],apix):
                    raise ValueError(f"{name}: anisotropic display voxels.")
                if not np.allclose([b.voxel_size.x,b.voxel_size.y,b.voxel_size.z],apix):
                    raise ValueError(f"{name}: embedding volume voxel size mismatch.")
                shape=np.asarray(a.data.shape[::-1])
            coord_apix=_positive(row.get("star_coordinate_apix"),apix)
            ignore=(row.get("star_ignore_shifts") or "false").strip().lower()
            if ignore not in ("true","false","0","1"):
                raise ValueError("star_ignore_shifts must be true or false.")
            ignore=ignore in ("true","1")
            coord_path=dest/"inputs"/f"{i:05d}.txt"
            if picks.suffix.lower()==".star":
                digest=hashlib.sha256(picks.read_bytes()).hexdigest()
                snapshot=dest/"inputs"/(digest+".star")
                if not snapshot.exists(): shutil.copyfile(picks,snapshot)
                if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=digest:
                    raise ValueError("STAR snapshot checksum mismatch.")
                imp=relion.read_particles(snapshot,name,shape,apix,coord_apix,not ignore)
                coords=imp.coordinates
                particle_list=snapshot
            else:
                base=(row.get("coordinate_base") or "0").strip()
                if base not in ("0", "1"): raise ValueError("coordinate_base must be 0 or 1.")
                coords=coordinates.normalize(metadata.load_particle_list(str(picks)),shape,int(base))
                particle_list=coord_path
            if coords.ndim!=2 or coords.shape[1]!=3 or not len(coords) or not np.isfinite(coords).all():
                raise ValueError(f"{name}: invalid or empty coordinate list.")
            xyz=np.rint(coords).astype(int)
            if np.any(xyz<0) or np.any(xyz>=shape):
                raise ValueError(f"{name}: coordinates outside supported bounds.")
            np.savetxt(coord_path,xyz,fmt="%d")
            out=dest/"outputs"/f"{i:05d}"
            filename=coord_path.stem+(".temb" if method=="tomotwin" else "_embeds.h5")
            command=[str(model_python),str(script),"-m",str(model),"-v",str(emb_volume),"-c",str(coord_path)]
            if batch_size: command += ["-b",str(batch_size)]
            jobs.append(dict(command=command,output=str(out),expected=filename,
                             coords_sha256=hashlib.sha256(coord_path.read_bytes()).hexdigest(),
                             coords=str(coord_path)))
            working_dir=resolve(row,"working_dir",False) or dest/"curation"/f"{i:05d}"
            if working_dir in workdirs:
                raise ValueError("Each tomogram needs a distinct working directory.")
            workdirs.add(working_dir)
            if working_dir.exists() and any(working_dir.iterdir()):
                raise ValueError(f"{working_dir}: use an empty working directory for a new embedding plan.")
            session.append(dict(tomogram=str(tomo),working_dir=str(working_dir),
                                embedded_particle_list=str(particle_list),
                                companion_tomogram=str(emb_volume) if emb_volume!=tomo else "",
                                apix=apix,star_coordinate_apix=coord_apix,star_ignore_shifts=str(ignore).lower(),coordinate_base=0,
                                **{method+"_embeddings":str(out/filename)}))
        (dest/"jobs.json").write_text(json.dumps(jobs,indent=2))
        with (dest/"session.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(session[0]))
            writer.writeheader(); writer.writerows(session)
        shutil.copyfile(runner_source,dest/"run_embedding.py")
        worker=["#!/bin/bash","set -euo pipefail",
                "exec "+shlex.join([str(model_python),str(dest/"run_embedding.py"),str(dest/"jobs.json")])+' "${SLURM_ARRAY_TASK_ID:?}"']
        (dest/"worker.sh").write_text("\n".join(worker)+"\n")
        sbatch=["sbatch","--job-name=pickymate-"+method,f"--array=0-{len(jobs)-1}%{parallel}",
                f"--cpus-per-task={cpus}",f"--mem={memory}",f"--time={walltime}",
                f"--gres={gpu}",f"--output={dest}/logs/%A_%a.log"]
        if partition: sbatch += ["--partition="+partition]
        if account: sbatch += ["--account="+account]
        sbatch.append(str(dest/"worker.sh"))
        (dest/"submit.sh").write_text("#!/bin/bash\nset -euo pipefail\n"+shlex.join(sbatch)+"\n")
        for p in (dest/"submit.sh",dest/"worker.sh"): p.chmod(0o755)
    except Exception:
        shutil.rmtree(dest)
        raise
    return dest/"submit.sh"
