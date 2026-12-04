import numpy as np
import pandas as pd
from pickymate import benchmark, spatial, checkpoint

def test_heldout():
    x=pd.DataFrame({"tomogram":np.repeat(["a","b","c"],4),"label":[0,0,1,1]*3,"e0":[-2,-1,1,2]*3,"template_score":[.1,.2,.8,.9]*3})
    r,curves=benchmark.evaluate(x,["e0"])
    assert len(r)==12 and (r.n_test==4).all() and (r.n_train==8).all()
    assert (r.average_precision==1).all()
    assert len(curves)>0

def test_spatial_reproducibility():
    m=np.ones((10,10,10),np.uint8)
    a=spatial.analyze([[1,1,1],[2,1,1],[8,8,8]],m,2,[0,3,10,30],9,42)
    b=spatial.analyze([[1,1,1],[2,1,1],[8,8,8]],m,2,[0,3,10,30],9,42)
    assert a["observed_pairs"]==[1,0,2]
    assert a["null_mean_pairs"]==b["null_mean_pairs"]

def test_checkpoint(tmp_path):
    p=tmp_path/"work";p.mkdir();(p/".relion").mkdir();(p/".relion"/"a").write_text("original")
    out=checkpoint.create(p,tmp_path/"snap")
    (p/".relion"/"a").write_text("changed")
    assert (out/".relion"/"a").read_text()=="original"
