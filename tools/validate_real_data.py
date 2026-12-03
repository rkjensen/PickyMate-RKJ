"""Real-data validation of the RKJ branch, using EMPIAR-10988 tutorial files.

No generated labels are used for reported scientific performance. If archive
annotations are unavailable, only unlabeled engineering checks are reported.
"""
import argparse
import json
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import urljoin, urlsplit
from html.parser import HTMLParser
import re
import hashlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import mrcfile
from pickymate import metadata, embeddings_io, adaptive_ranking, benchmark, structural, relion

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE="https://ftp.ebi.ac.uk/empiar/world_availability/10988/data/DEF/"

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":
            href=dict(attrs).get("href")
            if href:self.links.append(href)

def read_url(url,timeout=25):
    with urlopen(Request(url,headers={"User-Agent":"PickyMate-RKJ validation"}),timeout=timeout) as response:
        return response.read()

def ground_truth_urls():
    start=ARCHIVE+"particle_lists/"
    queue=[(start,0)];seen=set();found={}
    while queue and len(seen)<20:
        url,depth=queue.pop(0)
        if url in seen:continue
        seen.add(url)
        parser=Links();parser.feed(read_url(url).decode("utf-8","replace"))
        for href in parser.links:
            target=urljoin(url,href)
            if not target.startswith(start) or target==url or "?" in target or "#" in target:continue
            if target.endswith("/") and depth<2:
                queue.append((target,depth+1))
            elif target.lower().endswith(".csv") and "ribo" in target.lower():
                for tomo in ("TS_027","TS_028"):
                    if tomo in target:
                        if tomo in found and found[tomo]!=target:raise ValueError(f"Ambiguous annotation for {tomo}")
                        found[tomo]=target
    if len(found)!=2:raise ValueError(f"Could not identify both ribosome annotations: {found}")
    return found

def load_truth(url,path):
    raw=Path(url).read_bytes() if Path(url).is_file() else read_url(url)
    path.write_bytes(raw)
    # Deposited coordinates are XYZ in the first three CSV columns.
    df=pd.read_csv(path,header=None)
    xyz=df.iloc[:,:3].apply(pd.to_numeric,errors="coerce")
    if len(xyz) and xyz.iloc[0].isna().all():xyz=xyz.iloc[1:]
    if xyz.empty or xyz.isna().any().any():raise ValueError("Invalid deposited coordinate CSV")
    return xyz.to_numpy(float)

def data():
    result={}
    for name in ("TS_027","TS_028"):
        p=ROOT/"tutorial"/"GapStop_ribosomes"/(name+".txt")
        e=ROOT/"tutorial"/"TomoTwin"/(name+".temb")
        u=ROOT/"tutorial"/"TomoTwin"/(name+".tumap")
        xyz=np.asarray(metadata.load_particle_list(str(p)),float)
        bundle=embeddings_io.load_embeddings("tomotwin",str(e),n_expected=len(xyz))
        emb=np.asarray(bundle["embeddings"],float)
        umap=embeddings_io.load_umap("tomotwin",str(u))
        assert np.isfinite(emb).all() and np.isfinite(xyz).all()
        assert np.allclose(xyz,bundle["coords_xyz"],atol=1,rtol=0)
        assert np.allclose(xyz,umap["coords_xyz"],atol=1,rtol=0)
        result[name]=(xyz,emb)
    return result

def embedding_smoke(tomos):
    report={}
    for name,(xyz,emb) in tomos.items():
        # Arbitrary reference groups chosen from the ends of the candidate list.
        # This is ONLY a numeric smoke test; they are not true labels.
        pos=[(i,i) for i in range(50)]
        neg=[(i,i) for i in range(len(xyz)-50,len(xyz))]
        targets=[(i,i) for i in range(50,len(xyz)-50)]
        timings={}
        for method in ("shrinkage","cosine","knn","logistic","uncertainty"):
            t=time.perf_counter()
            scores,n=adaptive_ranking.rank_rows(targets,pos,neg,emb,method=method)
            assert len(scores)==len(targets) and np.isfinite(list(scores.values())).all()
            timings[method]=round(time.perf_counter()-t,4)
        report[name]=dict(candidates=len(xyz),dimensions=emb.shape[1],scored=len(targets),seconds=timings)
    return report

def benchmark_real(tomos,out,urls):
    frames=[];info={}
    for name,(xyz,emb) in tomos.items():
        truth=load_truth(urls[name],out/(name+"_truth.csv"))
        d,_=cKDTree(truth).query(xyz,k=1)
        label=(d<=10).astype(int)
        # Tutorial only contains candidate order, not raw TM scores.
        # Monotonic rank is the baseline; no claim to raw scores.
        rank=1-np.arange(len(xyz))/max(1,len(xyz)-1)
        nn=cKDTree(xyz).query(xyz,k=2)[0][:,1]
        df=pd.DataFrame(emb,columns=[f"e{i}" for i in range(emb.shape[1])])
        df["tomogram"]=name;df["label"]=label;df["template_score"]=rank;df["nearest_neighbor_vox"]=nn
        frames.append(df)
        info[name]=dict(deposited=len(truth),positive_candidates=int(label.sum()),candidate_count=len(xyz),annotation_url=urls[name])
    df=pd.concat(frames,ignore_index=True)
    metrics,curves=benchmark.evaluate(df,[f"e{i}" for i in range(tomos["TS_027"][1].shape[1])],["nearest_neighbor_vox"])
    metrics.to_csv(out/"metrics.csv",index=False);curves.to_csv(out/"curves.csv",index=False)
    return dict(radius_voxels=10,annotation_info=info,metrics=metrics.to_dict("records"))

def fetch_volume(path):
    # Keep the actual archive file intact. No synthetic data fallback.
    import subprocess
    url=ARCHIVE+"tomograms/TS_028.rec"
    subprocess.run(["curl","--fail","--location","--retry","2","--connect-timeout","15","--max-time","360","-o",str(path),url],check=True)
    return url

def volume_test(tomos,out,local_volume=None,volume_url=None,truth_path=None):
    path=Path(local_volume) if local_volume else out/"TS_028.rec"
    if local_volume:
        url=str(path.resolve())
    elif volume_url:
        import subprocess
        subprocess.run(["curl","--fail","--location","--connect-timeout","15","--max-time","360","-o",str(path),volume_url],check=True)
        url=volume_url
    else:
        url=fetch_volume(path)
    xyz,emb=tomos["TS_028"]
    with mrcfile.mmap(path,mode="r",permissive=True) as f:
        vol=f.data
        shape=np.asarray(vol.shape[::-1])
        a=float(f.voxel_size.x)
        assert vol.ndim==3 and abs(a-13.48)<.03
        out_of_bounds=~np.all((xyz>=0)&(xyz<shape),axis=1)
        n_oob=int(out_of_bounds.sum())
        print("COORDINATE GRID",json.dumps(dict(shape_xyz=shape.tolist(),candidate_min=xyz.min(0).tolist(),candidate_max=xyz.max(0).tolist(),out_of_bounds=n_oob)),flush=True)
        # Tutorial coordinates include 1 and the full dimension along axes.
        # That is consistent with one-based indexing, but not proof of it.
        # Do not silently clip or shift; test the strictly interior subset,
        # and quantify sensitivity to an explicitly hypothetical -1 offset.
        assert np.all(xyz>=0) and np.all(xyz<=shape) and n_oob<len(xyz)*.01, "Candidate grid differs beyond the edge convention"
        eligible=np.flatnonzero(np.all((xyz>=20)&(xyz<shape-20),axis=1))
        label_sensitivity=None
        if truth_path:
            truth=load_truth(truth_path,out/"TS_028_volume_truth.csv")
            tree=cKDTree(truth)
            d,_=tree.query(xyz)
            d1,_=tree.query(xyz-1)
            label_sensitivity=dict(raw_positive=int((d<=10).sum()),minus_one_positive=int((d1<=10).sum()),changed=int(((d<=10)!=(d1<=10)).sum()))
            eligible=eligible[d[eligible]<=10]
        assert len(eligible)>=64
        ids=eligible[:64]
        coords=xyz[ids]
        # Real density, real candidate positions; the rotations are imposed
        # test rotations, NOT deposited orientations.
        avg,support=structural.average(vol,coords,32,normalize=True)
        assert np.isfinite(avg).all() and support.min()==64
        matrices=[structural.rotation([float(i%4)*90,0,0],"active") for i in range(len(coords))]
        rotated,w=structural.average(vol,coords,32,matrices,normalize=True)
        assert np.isfinite(rotated).all() and w.min()==64
        crop,valid=structural.aligned_crop(vol,coords[0],32)
        assert np.all(valid>.999)
        delta,score=structural.recenter_suggestion(crop,crop,2)
        assert np.all(delta==0) and score>.999
        displaced,_=structural.aligned_crop(vol,coords[0]+np.array([2,0,0]),32)
        offset,displaced_score=structural.recenter_suggestion(displaced,crop,3)
        assert np.array_equal(offset,[-2,0,0]) and displaced_score>.99
        # STAR created from real coordinates to exercise conversion and
        # metadata roundtrip, NOT claimed to be a deposited RELION file.
        import starfile
        from types import SimpleNamespace
        p=out/"real_coords_generated.star"
        tab=pd.DataFrame(dict(rlnTomoName=["TS_028"]*64,
            rlnCoordinateX=coords[:,0],rlnCoordinateY=coords[:,1],rlnCoordinateZ=coords[:,2],
            rlnAngleRot=np.arange(64,dtype=float)))
        starfile.write({"particles":tab},p)
        imp=relion.read_particles(p,"TS_028",shape,a)
        assert np.allclose(imp.coordinates,coords)
        recs=[SimpleNamespace(uid=i,x=int(round(x)),y=int(round(y)),z=int(round(z))) for i,(x,y,z) in enumerate(coords)]
        relion.record_import(out/"roundtrip",imp,recs)
        n=relion.export_particles(out/"roundtrip",recs[:16],out/"real_coords_subset.star")
        assert n==16
        for name,data in (("average",avg),("rotated_preview",rotated),("support",support)):
            with mrcfile.new(out/(name+".mrc"),overwrite=True) as m:m.set_data(data);m.voxel_size=a
        shape_zyx=list(vol.shape)
    # Exercise the actual Qt window with real volume and 64 experimental picks.
    # Native memmap avoids making a second full-volume RAM copy.
    import argparse
    from PySide6 import QtWidgets
    from pickymate.main_window import TomoBoxer
    from pickymate.structural_dialogs import run_worker
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    opt=argparse.Namespace(mode="3D", label=None, clean=False, apix=None,
        working_dir=str(out/"gui_work"), particle_lists=[str(p)], native_memmap=True,
        companion_tomogram=None, embedded_particle_list=None, cryosiam_embeddings=None,
        cryosiam_umap=None, tomotwin_embeddings=None, tomotwin_umap=None)
    win=TomoBoxer(opt,datafile=str(path))
    win.show(); app.processEvents()
    assert len(win.boxes)==64
    win.boxesviewer.replace_selection([b.uid for b in win.boxes[:4]])
    assert len(win.boxesviewer.selected_uids())==4
    preview,weights=run_worker(win,4,lambda cancel,progress:structural.average(win.data.data,coords[:4],32,cancel=cancel,progress=progress))
    assert np.isfinite(preview).all() and weights.min()==4
    win.close_for_switch();app.processEvents()
    return dict(source=url,shape_zyx=shape_zyx,voxel_A=a,particles=64,box=32,
                    support_min=float(support.min()),recenter_self_correlation=float(score),star_subset=n,
                    shift_recovery_xyz=offset.tolist(),shift_recovery_correlation=float(displaced_score),
                    gui_selected=4,gui_worker_passed=True,ground_truth_matched=bool(truth_path),
                    out_of_bounds_candidates=n_oob,label_offset_sensitivity=label_sensitivity,
                    coordinates="strictly interior subset, no automatic offset or clipping",
                    angles="imposed test rotations only",star="generated from actual coordinates")
def portal_truth(out):
    """Only accept the author's ground-truth point coordinates at 13.48 A."""
    from cryoet_data_portal import Client, AnnotationFile
    client=Client()
    paths={}
    for name in ("TS_027","TS_028"):
        files=AnnotationFile.find(client,[
            AnnotationFile.annotation_shape.annotation.run.dataset_id==10000,
            AnnotationFile.annotation_shape.annotation.run.name==name,
            AnnotationFile.annotation_shape.annotation.object_name=="cytosolic ribosome",
            AnnotationFile.annotation_shape.annotation.ground_truth_status==True,
            AnnotationFile.format=="ndjson"])
        selected=[f for f in files if f.annotation_shape.annotation.deposition_id==10000
                  and f.source=="dataset_author"
                  and abs(float(f.tomogram_voxel_spacing.voxel_spacing)-13.48)<.02]
        if len(selected)!=1:
            raise ValueError(f"{name}: require one author point annotation on original sampling; got {len(selected)}")
        f=selected[0]
        raw=read_url(f.https_path)
        data=[json.loads(line) for line in raw.splitlines() if line.strip()]
        if any(p.get("type") not in ("point","orientedPoint") for p in data):
            raise ValueError("Not a point annotation.")
        xyz=np.asarray([[p["location"][k] for k in "xyz"] for p in data],float)
        path=out/(name+"_portal_source.csv")
        np.savetxt(path,xyz,delimiter=",")
        print("PORTAL ANNOTATION",name,f.https_path,len(xyz),flush=True)
        paths[name]=str(path)
    return paths

def portal_volume_url():
    from cryoet_data_portal import Client, Tomogram
    results=Tomogram.find(Client(),[Tomogram.run.dataset_id==10000,
                                   Tomogram.run.name=="TS_028"])
    selected=[t for t in results if t.is_author_submitted and t.deposition_id==10000
              and abs(float(t.voxel_spacing)-13.48)<.02
              and int(t.size_x)==960 and int(t.size_y)==928
              and all(getattr(t,"offset_"+k) in (0,None) for k in "xyz")]
    if len(selected)!=1:
        print("AVAILABLE PORTAL TOMOGRAMS",[(t.id,t.name,t.size_x,t.size_y,t.size_z,t.voxel_spacing,t.is_author_submitted,t.offset_x,t.offset_y,t.offset_z) for t in results],flush=True)
        raise ValueError(f"Expected one original-grid author tomogram, found {len(selected)}")
    print("PORTAL TOMOGRAM",selected[0].https_mrc_file,flush=True)
    return selected[0].https_mrc_file

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    parser.add_argument("--mode",choices=["embeddings","volume"],required=True)
    parser.add_argument("--truth-027");parser.add_argument("--truth-028")
    parser.add_argument("--volume",help="Local original TS_028 reconstruction")
    parser.add_argument("--portal",action="store_true",help="Use CryoET Data Portal dataset 10000 if original archive is inaccessible")
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    report={"dataset":"EMPIAR-10988","mode":args.mode}
    try:
        tomos=data()
        if args.mode=="embeddings":
            report["embedding_smoke"]=embedding_smoke(tomos)
            print("REAL EMBEDDING SMOKE",json.dumps(report["embedding_smoke"]),flush=True)
            try:
                if args.truth_027 and args.truth_028:
                    urls={"TS_027":args.truth_027,"TS_028":args.truth_028}
                elif args.portal:
                    urls=portal_truth(out)
                else:
                    urls=ground_truth_urls()
                report["benchmark"]=benchmark_real(tomos,out,urls)
                print("REAL BENCHMARK",json.dumps(report["benchmark"]),flush=True)
            except Exception as exc:
                report["benchmark_blocker"]=str(exc)
                print("BENCHMARK BLOCKED",repr(exc),flush=True)
                raise
        else:
            volume_url=portal_volume_url() if args.portal and not args.volume else None
            truth_path=portal_truth(out)["TS_028"] if args.portal else args.truth_028
            report["volume"]=volume_test(tomos,out,args.volume,volume_url,truth_path)
            print("REAL VOLUME",json.dumps(report["volume"]),flush=True)
    finally:
        (out/"report.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
