import numpy as np
import pandas as pd
import pytest
import starfile
from types import SimpleNamespace
from pickymate import relion, metadata, features, multiclass

def test_dataset_export_classes(tmp_path):
    p=tmp_path/"in.star"
    starfile.write({"particles":pd.DataFrame({"rlnTomoName":["A","B"],"rlnCoordinateX":[5,6],"rlnCoordinateY":[5,6],"rlnCoordinateZ":[5,6],"rlnAngleRot":[1,2]})},p)
    dirs=[]
    for i,t in enumerate(("A","B")):
        d=tmp_path/t; d.mkdir(); dirs.append(d)
        imp=relion.read_particles(p,t,(20,20,20),1.)
        x,y,z=imp.coordinates[0]
        part=SimpleNamespace(uid=0,x=x,y=y,z=z)
        relion.record_import(d,imp,[part])
        metadata.save_class_records(str(d),"Species "+t,[dict(x=x,y=y,z=z,uid=0,embedding_row=0,score=None)])
    outputs=relion.export_dataset(dirs,tmp_path/"out",{"Species A":1,"Species B":2})
    assert len(outputs)==1 and outputs[0][1]==2
    table=starfile.read(outputs[0][0])
    assert list(table.rlnClassNumber)==[1,2]
    assert list(table.rlnAngleRot)==[1,2]
    assert relion.reserved_uid(dirs[0])==0

def test_context_geometry():
    v=np.indices((21,21,21))[2].astype(float)
    mask=np.zeros(v.shape,bool); mask[:,:,10]=True
    f=features.context_features(v,[[13,10,10],[15,10,10]],2.,radius=2,mask=mask,axes=[[1,0,0],[0,1,0]])
    np.testing.assert_allclose(f.membrane_distance_A,[6,10])
    np.testing.assert_allclose(f.membrane_axis_abs_cos,[1,0],atol=1e-6)
    np.testing.assert_allclose(f.nearest_particle_A,[4,4])

def test_multiclass_context_and_missing():
    x=np.array([[-3,0],[-2,0],[0,3],[0,2],[3,0],[2,0]],float)
    labels=["A","A","B","B","C","C"]
    c=x[:,:1]
    result=multiclass.predict(x,labels,x[[0,2,4]],c,c[[0,2,4]])
    assert list(result.suggested_set)==["A","B","C"]
    assert np.allclose(result[["p:A","p:B","p:C"]].sum(axis=1),1)
    with pytest.raises(ValueError,match="Missing"):
        multiclass.predict(x,labels,x[:1],c,[[np.nan]])
