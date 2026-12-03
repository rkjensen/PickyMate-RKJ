from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import starfile
from pickymate import categories, relion
from conftest import COORDS, CLUSTER_A, CLUSTER_B, close_window

def test_star_with_embeddings_and_restart(tomo, open_window, tmp_path):
    p=tmp_path/"particles.star"
    xyz=np.asarray(COORDS,float)
    table=pd.DataFrame({"rlnTomoName":["TS_A"]*len(xyz),
                        "rlnCoordinateX":xyz[:,0]+.4,
                        "rlnCoordinateY":xyz[:,1],
                        "rlnCoordinateZ":xyz[:,2],
                        "rlnOriginXAngst":np.full(len(xyz),4.),
                        "rlnOriginYAngst":np.zeros(len(xyz)),
                        "rlnOriginZAngst":np.zeros(len(xyz)),
                        "rlnAngleRot":np.arange(len(xyz),dtype=float)})
    starfile.write({"particles":table,"optics":pd.DataFrame({"rlnOpticsGroup":[1]})},p)
    tomo["embedded_particle_list"]=str(p)
    win=open_window(tomo)
    assert len(win.boxes)==len(xyz)
    assert all((b.x,b.y,b.z)==COORDS[b.embedding_row] for b in win.boxes)
    target=next(c for c in win.sets if c not in categories.FIXED_CLASS_IDS)
    win.send_to_confirmed([i for i,b in enumerate(win.boxes) if b.embedding_row in CLUSTER_A[:3]])
    win.send_to_recycle_bin([i for i,b in enumerate(win.boxes) if b.embedding_row in CLUSTER_B[:3]])
    result=win.compute_mahalanobis(categories.CONFIRMED_ID,target,"tomotwin",
                                  negative_classid=categories.RECYCLE_BIN_ID,ranking_method="logistic")
    assert result["scored"]==14
    ranked=sorted((b.score,b.embedding_row) for b in win.boxes if b.classid==target)
    assert {row for _,row in ranked[:7]}==set(CLUSTER_A[3:])
    close_window(win)
    p.unlink()
    win=open_window(tomo,first_open=False)
    confirmed=[b for b in win.boxes if b.classid==categories.CONFIRMED_ID]
    dest=tmp_path/"export.star"
    assert relion.export_particles(win.picksdir,confirmed,dest)==3
    table=starfile.read(dest,always_dict=True)
    assert list(table["particles"].rlnAngleRot)==CLUSTER_A[:3]
    assert "optics" in table

def test_new_ranking_controls_present(tomo,open_window):
    win=open_window(tomo)
    combo=win.boxesviewer.ranking.ranking_method_combo
    assert {combo.itemData(i) for i in range(combo.count())}=={"original","shrinkage","cosine","knn","logistic","uncertainty"}
    assert combo.currentData()=="original"
