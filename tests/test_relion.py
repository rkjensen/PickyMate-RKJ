from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import starfile
from pickymate.relion import read_particles, record_import, export_particles

def test_preserve_relion_metadata(tmp_path):
    p = tmp_path / "input.star"
    table = pd.DataFrame(dict(rlnTomoName=["A","B","A"],
        rlnCenteredCoordinateXAngst=[20.,0.,40.],
        rlnCenteredCoordinateYAngst=[0.,0.,0.],
        rlnCenteredCoordinateZAngst=[0.,0.,0.],
        rlnOriginXAngst=[4.,0.,0.],rlnOriginYAngst=[0.,0.,0.],rlnOriginZAngst=[0.,0.,0.],
        rlnAngleRot=[13.,29.,47.],rlnOpticsGroup=[1,1,1]))
    starfile.write({"optics":pd.DataFrame({"rlnOpticsGroup":[1]}),"particles":table},p)
    imp=read_particles(p,"A",(100,100,100),4.)
    assert imp.rows == [0,2]
    assert np.allclose(imp.coordinates, [[54,50,50],[60,50,50]])
    particles=[SimpleNamespace(uid=i,x=int(x),y=int(y),z=int(z)) for i,(x,y,z) in enumerate(imp.coordinates)]
    record_import(tmp_path,imp,particles)
    p.unlink()
    out=tmp_path/"out.star"
    assert export_particles(tmp_path,[particles[1]],out)==1
    result=starfile.read(out,always_dict=True)
    assert result["particles"].rlnAngleRot.iloc[0]==47
    assert "optics" in result
    particles[1].x+=1
    with pytest.raises(ValueError,match="manual, moved"):
        export_particles(tmp_path,particles,out)

def test_legacy_scaling(tmp_path):
    p=tmp_path/"legacy.star"
    starfile.write(pd.DataFrame(dict(rlnCoordinateX=[40.],rlnCoordinateY=[40.],rlnCoordinateZ=[40.],
        rlnOriginX=[4.],rlnOriginY=[0.],rlnOriginZ=[0.])),p)
    assert np.allclose(read_particles(p,"T",(100,100,100),4.,2.).coordinates,[[18,20,20]])
    assert np.allclose(read_particles(p,"T",(100,100,100),4.,2.,False).coordinates,[[20,20,20]])
