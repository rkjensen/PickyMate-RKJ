import pytest
import numpy as np
import pandas as pd
import starfile
from types import SimpleNamespace
from pickymate import metadata,relion

def test_save_failure_preserves_original(tmp_path):
    a=dict(x=1,y=2,z=3,uid=7,embedding_row=4,score=.1)
    metadata.save_class_records(str(tmp_path),"Confirmed",[a])
    p=metadata.class_file(str(tmp_path),"Confirmed")
    from pathlib import Path
    old=Path(p).read_bytes()
    def fail():
        yield dict(a,x=9)
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):metadata.save_class_records(str(tmp_path),"Confirmed",fail())
    assert Path(p).read_bytes()==old
    assert not list(tmp_path.glob(".picks-*"))

def test_centered_fractional_optics_roundtrip(tmp_path):
    table=pd.DataFrame({"rlnTomoName":["A","A"],"rlnCenteredCoordinateXAngst":[5.25,-8.5],"rlnCenteredCoordinateYAngst":[0.5,2.25],"rlnCenteredCoordinateZAngst":[-3.5,4.75],"rlnOriginXAngst":[.75,-.5],"rlnOriginYAngst":[-1.,2.],"rlnOriginZAngst":[0.5,-1.25],"rlnAngleRot":[30.25,45.125],"rlnAngleTilt":[15.75,90.5],"rlnAnglePsi":[2.125,-3.5],"rlnOpticsGroup":[1,2]})
    optics=pd.DataFrame({"rlnOpticsGroup":[1,2],"rlnImagePixelSize":[2.5,5.]})
    path=tmp_path/"in.star";starfile.write({"optics":optics,"particles":table},path)
    imp=relion.read_particles(path,"A",(64,64,64),5)
    np.testing.assert_allclose(imp.coordinates,32+(table[relion.CENTERED].to_numpy()-table[relion.ORIGIN_A].to_numpy())/5)
    parts=[SimpleNamespace(uid=i,x=int(round(x)),y=int(round(y)),z=int(round(z))) for i,(x,y,z) in enumerate(imp.coordinates)]
    relion.record_import(tmp_path,imp,parts)
    out=tmp_path/"out.star";relion.export_particles(tmp_path,parts,out)
    got=starfile.read(out,always_dict=True)
    pd.testing.assert_frame_equal(got["particles"],table,check_dtype=False)
    pd.testing.assert_frame_equal(got["optics"],optics,check_dtype=False)
