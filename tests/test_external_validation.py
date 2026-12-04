import numpy as np
import mrcfile
import pytest
from scipy.spatial.transform import Rotation
from tools.compare_external_sta import compare_maps,compare_poses
from pickymate import wedge_preview as w, structural

def test_external_pose_uid_alignment(tmp_path):
    a=tmp_path/"a.npz";b=tmp_path/"b.npz"
    R=Rotation.from_euler("z",[[10],[20]],degrees=True).as_matrix()
    d=np.array([[1,2,3],[-1,0,1]])
    np.savez(a,uid=[3,9],rotation=R,shift_xyz=d)
    np.savez(b,uid=[9,3],rotation=R[::-1],shift_xyz=d[::-1])
    v=compare_poses(a,b)
    assert v["median_angle_deg"]<1e-8 and v["median_shift_vox"]==0

def test_external_map_grid(tmp_path):
    v=np.random.default_rng(42).normal(size=(16,)*3).astype(np.float32)
    a=tmp_path/"a.mrc";b=tmp_path/"b.mrc"
    for p,s in ((a,4),(b,4)):
        with mrcfile.new(p) as f:f.set_data(v);f.voxel_size=s
    result=compare_maps(a,b)
    assert result["correlation"]==pytest.approx(1)
    assert all(r["fsc"]==pytest.approx(1) for r in result["fsc"])
    with mrcfile.open(b,mode="r+") as f:f.voxel_size=5
    with pytest.raises(ValueError,match="grids"):compare_maps(a,b)

def test_fractional_crop_center():
    z,y,x=np.indices((48,)*3,dtype=np.float32)
    v=2*x+3*y+5*z
    coords=[15.25,19.5,23.75]
    crop,s=structural.aligned_crop(v,coords,16)
    assert crop[8,8,8]==pytest.approx(np.dot(coords,[2,3,5]),abs=1e-5)
    assert np.all(s>.999)

def test_illustrative_ctf_hermitian():
    c=w.ctf(24,13.48,20000)
    ix=np.ix_(*[(-np.arange(24))%24]*3)
    np.testing.assert_allclose(c,c[ix])
    assert np.max(abs(c))<=1.00001
