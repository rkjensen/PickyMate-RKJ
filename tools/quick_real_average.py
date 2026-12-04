"""Compute a real unaligned ribosome average and independent half averages.

The author point annotations have no Euler angles. This is a translation-
centered, unaligned density preview; no template fitting or synthetic density.
"""
from pathlib import Path
import argparse
import json
import base64
import time
import numpy as np
import mrcfile
from scipy.spatial import cKDTree
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pickymate import structural, coordinates
from validate_real_data import data, portal_truth, portal_volume_url, load_truth
import subprocess

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    p.add_argument("--volume")
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    url=portal_volume_url() if not args.volume else str(Path(args.volume).resolve())
    path=Path(args.volume) if args.volume else out/"TS_028.mrc"
    if not args.volume:
        subprocess.run(["curl","-fL","--retry","2","--max-time","360","-o",str(path),url],check=True)
    truth=load_truth(portal_truth(out)["TS_028"],out/"truth.csv")
    raw,emb=data()["TS_028"]
    rng=np.random.default_rng(42)
    with mrcfile.mmap(path,mode="r",permissive=True) as f:
        v=f.data;shape=np.asarray(v.shape[::-1]);a=float(f.voxel_size.x)
        assert tuple(shape)==(960,928,500) and abs(a-13.48)<.03
        xyz=coordinates.normalize(raw,shape,1)
        assert len(xyz)==16737
        tree=cKDTree(truth);dist,_=tree.query(xyz)
        # Use independent deposited particle centers, not ranked predictions.
        eligible=truth[np.all((truth>=32)&(truth<shape-32),axis=1)]
        chosen=eligible[rng.choice(len(eligible),512,replace=False)]
        # Spatially offset controls, avoiding all deposited ribosome centers.
        direction=rng.normal(size=chosen.shape);direction/=np.linalg.norm(direction,axis=1)[:,None]
        control=chosen+direction*22
        valid=np.all((control>=18)&(control<shape-18),axis=1)&(tree.query(control)[0]>12)
        control=control[valid]
        assert len(control)>32
        t=time.perf_counter()
        # Real GUI import + worker, on subset; no fabricated orientation.
        from PySide6 import QtWidgets
        from pickymate.main_window import TomoBoxer
        from pickymate.structural_dialogs import run_worker
        app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        # Import one-based text with all boundary cases plus selected centers.
        # The full dataset normalization above ensures no edge loss.
        test_path=out/"selected_one_based.txt"
        np.savetxt(test_path,np.rint(chosen).astype(int)+1,fmt="%d")
        opt=argparse.Namespace(mode="3D",label=None,clean=False,apix=None,
            working_dir=str(out/"gui_work"),particle_lists=[str(test_path)],
            native_memmap=True,companion_tomogram=None,embedded_particle_list=None,
            cryosiam_embeddings=None,cryosiam_umap=None,tomotwin_embeddings=None,tomotwin_umap=None,coordinate_base=1)
        win=TomoBoxer(opt,datafile=str(path))
        win.show();app.processEvents()
        assert len(win.boxes)==512
        centers=np.asarray([[b.x,b.y,b.z] for b in win.boxes])
        np.testing.assert_array_equal(centers,np.rint(chosen))
        win.boxesviewer.replace_selection([b.uid for b in win.boxes])
        assert len(win.boxesviewer.selected_uids())==512
        avg,support=run_worker(win,512,lambda cancel,progress:structural.average(win.data.data,centers,32,normalize=True,cancel=cancel,progress=progress))
        win.close_for_switch();app.processEvents()
        half1,w1=structural.average(v,centers[:256],32,normalize=True)
        half2,w2=structural.average(v,centers[256:],32,normalize=True)
        np.testing.assert_allclose(avg,(half1+half2)/2,atol=1e-6)
        neg,wn=structural.average(v,np.rint(control),32,normalize=True)
        assert support.min()==512 and np.isfinite(avg).all()
        def corr(x,y):
            return float(np.corrcoef(x.ravel(),y.ravel())[0,1])
        d=32;g=np.indices((d,)*3)-d//2;rad=np.sqrt(np.sum(g*g,axis=0))
        sphere=rad<=10
        metrics=dict(dataset="EMPIAR-10988 TS_028",source=url,voxel_A=a,particles=512,control_particles=len(control),
                     box_voxels=32,box_A=32*a,full_support=float(support.min()),half_map_correlation=corr(half1,half2),
                     central_half_map_correlation=corr(half1[sphere],half2[sphere]),
                     control_correlation=corr(avg[sphere],neg[sphere]),
                     corrected_candidate_matches=int((dist<=10).sum()),elapsed_seconds=time.perf_counter()-t,
                     orientation="none; deposited point centers, rounded to voxels",gui_worker=True)
        maps={"average":avg,"half1":half1,"half2":half2,"offset_control":neg,"support":support}
        for name,arr in maps.items():
            with mrcfile.new(out/(name+".mrc"),overwrite=True) as m:m.set_data(arr.astype(np.float32));m.voxel_size=a
        fig=Figure(figsize=(8,8),facecolor="white");FigureCanvasAgg(fig)
        fig.suptitle("EMPIAR-10988 TS_028 | unaligned ribosome preview",fontsize=13)
        lim=float(np.percentile(np.abs(avg),99))
        for i,(name,arr) in enumerate(list(maps.items())[:4]):
            for j,img in enumerate((arr[d//2],arr[:,d//2,:],arr[:,:,d//2])):
                ax=fig.add_subplot(4,3,i*3+j+1);ax.imshow(img,cmap="gray",vmin=-lim,vmax=lim)
                ax.set_xticks([]);ax.set_yticks([])
                if i==0:ax.set_title(("XY","XZ","YZ")[j])
                if j==0:ax.set_ylabel(name.replace("_"," "))
        fig.tight_layout(rect=(0,0,1,.95));fig.savefig(out/"average_preview.png",dpi=140)
        # Compact PNG of the actual central slices, for transferring the result
        # through GitHub logs without fabricating or re-rendering data.
        from PIL import Image
        tile=np.concatenate([avg[d//2],avg[:,d//2,:],avg[:,:,d//2]],axis=1)
        image=Image.fromarray(np.uint8(np.clip((tile/lim+1)*127.5,0,255)))
        image.save(out/"central_slices.png")
        print("AVERAGE_PNG_BASE64 "+base64.b64encode((out/"central_slices.png").read_bytes()).decode(),flush=True)
        print("REAL_AVERAGE "+json.dumps(metrics),flush=True)
        (out/"average_report.json").write_text(json.dumps(metrics,indent=2))
if __name__=="__main__":main()
