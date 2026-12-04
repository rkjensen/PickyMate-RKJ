import numpy as np
import pandas as pd
import pytest
from pickymate import metadata
from pickymate.main_window import TomoBoxer
from conftest import options, close_window, COORDS

def test_one_based_gui_and_attachment(tomo,qapp,tmp_path):
    p=tmp_path/"one.txt"
    np.savetxt(p,np.asarray(COORDS)+1,fmt="%d")
    e=pd.read_pickle(tomo["tomotwin_embeddings"])
    u=pd.read_pickle(tomo["tomotwin_umap"])
    e[["X","Y","Z"]]+=1;u[["X","Y","Z"]]+=1
    ep=tmp_path/"one.temb";up=tmp_path/"one.tumap"
    e.to_pickle(ep);u.to_pickle(up)
    opt=options(working_dir=str(tmp_path/"work"),coordinate_base=1,
        embedded_particle_list=str(p),tomotwin_embeddings=str(ep),tomotwin_umap=str(up))
    win=TomoBoxer(opt,datafile=tomo["tomogram"])
    try:
        assert len(win.boxes)==len(COORDS)
        assert [(b.x,b.y,b.z) for b in win.boxes]==COORDS
        win.attach_embeddings("tomotwin",str(ep),str(up),coordinate_base=1)
        with pytest.raises(ValueError,match="don't match"):
            win.attach_embeddings("tomotwin",str(ep),str(up),coordinate_base=0)
        wrong=u.copy();wrong["X"]+=1
        wp=tmp_path/"wrong.tumap";wrong.to_pickle(wp)
        original=win.embedding_spaces["tomotwin"]["array"]
        with pytest.raises(ValueError):
            win.attach_embeddings("tomotwin",str(ep),str(wp),coordinate_base=1)
        assert win.embedding_spaces["tomotwin"]["array"] is original
        with pytest.raises(ValueError,match="already attached"):
            win.import_particle_list_with_embeddings(str(p),str(ep),method="tomotwin",live=False)
    finally:
        close_window(win)
    win=TomoBoxer(options(working_dir=str(tmp_path/"work")),datafile=tomo["tomogram"])
    try: assert [(b.x,b.y,b.z) for b in win.boxes]==COORDS
    finally: close_window(win)

def test_invalid_coordinate_import_is_atomic(tomo,qapp,tmp_path):
    win=TomoBoxer(options(working_dir=str(tmp_path/"work")),datafile=tomo["tomogram"])
    try:
        p=tmp_path/"invalid.txt";p.write_text("1 1 1\n64 1 1\n")
        before=dict(win.sets)
        with pytest.raises(ValueError,match="outside volume"):
            win.import_particle_list(str(p),live=False)
        assert win.sets==before and len(win.boxes)==0
        win.import_particle_list(str(p),live=False,coordinate_base=1)
        assert [(b.x,b.y,b.z) for b in win.boxes]==[(0,0,0),(63,0,0)]
    finally:close_window(win)
