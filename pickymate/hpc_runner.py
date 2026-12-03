"""Standalone worker: runs in the model environment, no PickyMate needed."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile


def run(plan,index):
    jobs=json.loads(Path(plan).read_text())
    if not 0<=index<len(jobs): raise ValueError("Job index outside plan.")
    job=jobs[index]
    if hashlib.sha256(Path(job["coords"]).read_bytes()).hexdigest()!=job["coords_sha256"]:
        raise ValueError("Coordinate input changed after planning.")
    output=Path(job["output"])
    if output.exists():
        if (output/job["expected"]).is_file() and (output/".complete").is_file():
            print(f"Already complete: {output}")
            return
        raise ValueError(f"Incomplete or conflicting output directory: {output}")
    stage=Path(tempfile.mkdtemp(prefix=".embedding-",dir=output.parent))
    try:
        subprocess.run(job["command"]+["-o",str(stage)],check=True)
        result=stage/job["expected"]
        if not result.is_file() or result.stat().st_size==0:
            raise RuntimeError("Embedding script did not create its expected output.")
        (stage/".complete").write_text("success\n")
        stage.rename(output)
    finally:
        if stage.exists(): shutil.rmtree(stage)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
