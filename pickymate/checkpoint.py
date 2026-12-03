"""Non-destructive working-directory snapshots."""
from pathlib import Path
import shutil
import tempfile
import json
from datetime import datetime,timezone

def create(source,destination):
    source=Path(source).resolve();dest=Path(destination).resolve()
    if not source.is_dir() or dest.exists() or source==dest or source in dest.parents:
        raise ValueError("Choose a new snapshot directory outside the working directory.")
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".checkpoint-",dir=dest.parent))
    try:
        # Copy working files, including hidden RELION metadata. Embedding
        # settings reference external files; those are not copied.
        shutil.copytree(source,stage/"working",symlinks=True)
        (stage/"checkpoint.json").write_text(json.dumps({"source":str(source),"created_utc":datetime.now(timezone.utc).isoformat()},indent=2))
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest/"working"
