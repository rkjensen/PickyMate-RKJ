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
    path.write_bytes(read_url(url))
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

def volume_test(tomos,out):
    path=out/"TS_028.rec"
    url=fetch_volume(path)
    xyz,emb=tomos["TS_028"]
    with mrcfile.mmap(path,mode="r",permissive=True) as f:
        vol=f.data
        shape=np.asarray(vol.shape[::-1])
        a=float(f.voxel_size.x)
        assert vol.ndim==3 and a>0
        eligible=np.flatnonzero(np.all((xyz>=20)&(xyz<shape-20),axis=1))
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
        return dict(source=url,shape_zyx=list(vol.shape),voxel_A=a,particles=64,box=32,
                    support_min=float(support.min()),recenter_self_correlation=float(score),star_subset=n,
                    angles="imposed test rotations only",star="generated from actual coordinates")
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    parser.add_argument("--mode",choices=["embeddings","volume"],required=True)
    parser.add_argument("--truth-027");parser.add_argument("--truth-028")
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    report={"dataset":"EMPIAR-10988","mode":args.mode}
    try:
        tomos=data()
        if args.mode=="embeddings":
            report["embedding_smoke"]=embedding_smoke(tomos)
            print("REAL EMBEDDING SMOKE",json.dumps(report["embedding_smoke"]),flush=True)
            try:
                urls={"TS_027":args.truth_027,"TS_028":args.truth_028} if args.truth_027 and args.truth_028 else ground_truth_urls()
                report["benchmark"]=benchmark_real(tomos,out,urls)
                print("REAL BENCHMARK",json.dumps(report["benchmark"]),flush=True)
            except Exception as exc:
                report["benchmark_blocker"]=str(exc)
                print("BENCHMARK BLOCKED",repr(exc),flush=True)
                raise
        else:
            report["volume"]=volume_test(tomos,out)
            print("REAL VOLUME",json.dumps(report["volume"]),flush=True)
    finally:
        (out/"report.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
