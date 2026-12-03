import csv
import json
import sys
from pathlib import Path
import mrcfile
import numpy as np
from pickymate import hpc, hpc_runner

def test_plan_and_mock_worker(tmp_path):
    tomo=tmp_path/"t.mrc"
    with mrcfile.new(tomo) as f:
        f.set_data(np.zeros((12,12,12),np.float32))
        f.voxel_size=2.
    picks=tmp_path/"picks.txt"; picks.write_text("5 6 7\n")
    model=tmp_path/"model.pth"; model.write_text("mock")
    root=tmp_path/"repo"; (root/"tools").mkdir(parents=True)
    script=root/"tools"/"tomotwin_embed_picks.py"
    script.write_text("import sys,pathlib\nargs=sys.argv\npathlib.Path(args[args.index('-o')+1],pathlib.Path(args[args.index('-c')+1]).stem+'.temb').write_text('mock embedding')\n")
    manifest=tmp_path/"in.csv"
    manifest.write_text("tomogram,picks\nt.mrc,picks.txt\n")
    plan=tmp_path/"plan"
    submit=hpc.prepare(manifest,plan,"tomotwin",model,sys.executable,root,parallel=2)
    assert "--array=0-0%2" in submit.read_text()
    hpc_runner.run(plan/"jobs.json",0)
    hpc_runner.run(plan/"jobs.json",0)
    with (plan/"session.csv").open() as f:
        session=list(csv.DictReader(f))
    assert Path(session[0]["tomotwin_embeddings"]).read_text()=="mock embedding"
