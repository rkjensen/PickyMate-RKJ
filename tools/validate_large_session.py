"""Large-scale offscreen GUI, persistence and ranking validation (synthetic)."""
import argparse,json,time,resource
from pathlib import Path
import numpy as np
import pandas as pd
import mrcfile
from PySide6 import QtWidgets
from pickymate.main_window import TomoBoxer
from pickymate import adaptive_ranking,metadata,checkpoint

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--n",type=int,default=100000)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(123);n=a.n;report={}
    xyz=rng.choice(96**3,n,replace=False)
    xyz=np.array(np.unravel_index(xyz,(96,)*3)).T[:,::-1]
    e=rng.normal(size=(n,32)).astype(np.float32)
    with mrcfile.new(out/"stress.mrc") as f:f.set_data(rng.normal(size=(96,)*3).astype(np.float32));f.voxel_size=10
    np.savetxt(out/"particles.txt",xyz,fmt="%d")
    t=pd.DataFrame({"coord_index":np.arange(n),"Z":xyz[:,2],"Y":xyz[:,1],"X":xyz[:,0]})
    for i in range(32):t[str(i)]=e[:,i].astype(np.float16)
    t.attrs["tomogram_input_shape"]=(96,)*3;t.to_pickle(out/"emb.temb")
    work=out/"work"
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    def opt(first):
        return argparse.Namespace(mode="3D",label=None,clean=False,apix=None,working_dir=str(work),particle_lists=None,
          native_memmap=False,companion_tomogram=None,embedded_particle_list=str(out/"particles.txt") if first else None,
          tomotwin_embeddings=str(out/"emb.temb") if first else None,tomotwin_umap=None,cryosiam_embeddings=None,cryosiam_umap=None,coordinate_base=0)
    t0=time.perf_counter();win=TomoBoxer(opt(True),datafile=str(out/"stress.mrc"));win.show();app.processEvents()
    assert len(win.boxes)==n
    report["gui_import_s"]=time.perf_counter()-t0
    t0=time.perf_counter();scores,_=adaptive_ranking.rank_rows([(i,i) for i in range(200,n)],[(i,i) for i in range(100)],[(i,i) for i in range(100,200)],e,method="logistic")
    assert len(scores)==n-200 and np.isfinite(list(scores.values())).all()
    report["logistic_rank_s"]=time.perf_counter()-t0
    t0=time.perf_counter();win.save_picks();win.close_for_switch();app.processEvents()
    report["save_close_s"]=time.perf_counter()-t0
    t0=time.perf_counter();win=TomoBoxer(opt(False),datafile=str(out/"stress.mrc"));win.show();app.processEvents()
    assert len(win.boxes)==n and len({b.uid for b in win.boxes})==n
    np.testing.assert_array_equal(np.array([[b.x,b.y,b.z] for b in sorted(win.boxes,key=lambda b:b.embedding_row)]),xyz)
    report["restart_s"]=time.perf_counter()-t0
    win.close_for_switch();app.processEvents()
    t0=time.perf_counter();snap=checkpoint.create(work,out/"checkpoint")
    assert snap.is_dir();report["checkpoint_s"]=time.perf_counter()-t0
    report.update(n=n,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,limitations="Synthetic volume/embeddings, offscreen, no UMAP or real GPU, single-class persistence only.")
    print("STRESS RESULT "+json.dumps(report),flush=True);(out/"stress_report.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
