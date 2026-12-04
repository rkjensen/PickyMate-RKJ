import numpy as np
from scipy.spatial.transform import Rotation
from pickymate import wedge_preview as w

def test_geometry_and_symmetry():
    h=w.transfer(24,[-60,0,60])
    assert h[0,0,3]>0.9 and h[3,0,0]==0
    assert h[0,3,0]>0.9
    ix=np.ix_(*[(-np.arange(24))%24]*3)
    np.testing.assert_array_equal(h,h[ix])
    R=Rotation.from_euler("z",90,degrees=True).as_matrix()
    np.testing.assert_allclose(w.transfer(24,[-60,0,60],rotation=R)[0,3,0],h[0,0,3],atol=1e-6)

def test_joint_pose():
    rng=np.random.default_rng(42)
    from scipy.ndimage import gaussian_filter
    ref=gaussian_filter(rng.normal(size=(24,)*3),1.2).astype(np.float32)
    mats=Rotation.random(12,random_state=rng).as_matrix()
    H=w.transfer(24,np.arange(-60,61,3))
    x=w.forward(ref,mats[7],H)
    d=np.array([2,-1,1])
    x=np.roll(x,d[::-1],axis=(0,1,2))
    b,band=w.bank(ref,mats,H)
    R,s,_=w.search(x,b,band,mats)
    np.testing.assert_allclose(R,mats[7]);np.testing.assert_array_equal(s,d)

def test_full_support_average():
    n=24;g=np.indices((n,)*3)-n//2
    v=np.exp(-np.sum(g*g,axis=0)/8).astype(np.float32)
    H=w.transfer(n,np.arange(-60,61,3))
    R=np.eye(3)
    x=w.forward(v,R,H)
    a,p,d=w.weighted_average([x],[R],[[0,0,0]],np.arange(-60,61,3))
    assert np.isfinite(a).all() and np.all(d>=0)
    assert np.corrcoef(a.ravel(),v.ravel())[0,1]>.8
