import numpy as np
from pickymate import structural as s

def test_rotation_and_average():
    v=np.zeros((31,31,31),np.float32);v[15,15,18]=1
    r=s.rotation([90,0,0],"active")
    a,w=s.aligned_crop(v,[15,15,15],11,r)
    # active reference-to-observed +90 deg: observed +X maps to reference -Y
    assert np.unravel_index(a.argmax(),a.shape)==(5,2,5)
    b,n=s.average(v,[[15,15,15],[15,15,15]],11,[r,r])
    np.testing.assert_allclose(a,b)
    assert n.max()==2

def test_edge_support():
    v=np.ones((20,20,20),np.float32)
    a,w=s.average(v,[[1,1,1]],9)
    assert np.all(a[w>0]==1)
    assert np.any(w==0)

def test_duplicates_not_transitive():
    keep,remove=s.duplicate_candidates([[0,0,0],[1,0,0],[2,0,0]],1.1,[3,2,1])
    assert list(keep)==[0,2] and list(remove)==[1]

def test_recenter():
    v=np.zeros((15,15,15),np.float32);v[7,7,9]=1
    ref=np.zeros_like(v);ref[7,7,7]=1
    d,score=s.recenter_suggestion(v,ref,3)
    assert list(d)==[2,0,0] and score>.99
