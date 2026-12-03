"""Check actual RELION metadata and an experimental average from EMPIAR-10064.

Public subtomo2Chimera example, pinned by the workflow. This compares
reference-to-observed matrices to independently generated ChimeraX placements.
It does not validate RELION 5 conventions or biological alignment in a tomogram.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import numpy as np
import pandas as pd
import mrcfile
import starfile
from pickymate import relion, structural

def main():
    p=argparse.ArgumentParser()
    p.add_argument("fixture")
    p.add_argument("out")
    args=p.parse_args()
    root=Path(args.fixture);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    source=root/"run_data_empiar10064.star"
    blocks=starfile.read(source,always_dict=True,parse_as_string=["rlnTomoName"])
    tab=blocks["particles"]
    tab=tab.loc[tab.rlnTomoName=="CTEM_tomo1"].reset_index(drop=True)
    assert len(tab)>100
    optics=blocks["optics"].iloc[0]
    coordinate_apix=float(optics.rlnTomoTiltSeriesPixelSize)
    display_apix=float(optics.rlnImagePixelSize)
    xyz=tab[relion.LEGACY].to_numpy(float)
    shifts=tab[relion.ORIGIN_A].to_numpy(float)
    expected=(xyz*coordinate_apix-shifts)/display_apix
    # Bounds are only a test envelope inferred from coordinates, not the
    # actual reconstructed tomogram dimensions.
    shape=np.ceil(expected.max(0)+32).astype(int)
    imp=relion.read_particles(source,"CTEM_tomo1",shape,display_apix,coordinate_apix)
    np.testing.assert_allclose(imp.coordinates,expected,rtol=0,atol=1e-8)
    parts=[SimpleNamespace(uid=i,x=int(round(x)),y=int(round(y)),z=int(round(z))) for i,(x,y,z) in enumerate(imp.coordinates)]
    relion.record_import(out/"work",imp,parts)
    indices=np.arange(0,len(parts),3)
    output=out/"subset.star"
    assert relion.export_particles(out/"work",[parts[i] for i in indices],output)==len(indices)
    got=starfile.read(output,always_dict=True,parse_as_string=["rlnTomoName"])
    pd.testing.assert_frame_equal(got["optics"],blocks["optics"],check_dtype=False,rtol=1e-6,atol=1e-6)
    pd.testing.assert_frame_equal(got["particles"].reset_index(drop=True),tab.iloc[indices].reset_index(drop=True),
                                  check_dtype=False,rtol=1e-6,atol=1e-6)
    rotations=np.asarray([structural.rotation(a,"relion") for a in tab[["rlnAngleRot","rlnAngleTilt","rlnAnglePsi"]].to_numpy(float)])
    # CXC is the independent example's own rounded 3x4 placement matrices.
    placements=[]
    for line in (root/"load_tomo1.cxc").read_text().splitlines():
        if line.startswith("view matrix mod #"):
            placements.append(np.asarray([float(x) for x in line.split(",")[1:]]).reshape(3,4))
    placements=np.asarray(placements)
    assert len(placements)==len(rotations)
    max_rot=float(np.max(np.abs(rotations-placements[:,:,:3])))
    assert max_rot<=.0051
    # External example places the center of the 64^3 map at the shifted coordinate.
    radius=np.full(3,(64-1)/2*display_apix)
    translated=expected*display_apix-rotations@radius
    max_trans=float(np.max(np.abs(translated-placements[:,:,3])))
    assert max_trans<=.015
    with mrcfile.open(root/"avg.mrc",permissive=True) as f:
        vol=np.asarray(f.data,dtype=np.float32)
    assert vol.shape==(64,64,64) and np.isfinite(vol).all() and vol.std()>0
    # Use experimental average density to exercise crop/average/shift math,
    # not to claim recovery of an average from noisy tomogram particles.
    coords=[32,32,32]
    crop,support=structural.aligned_crop(vol,coords,32)
    assert np.all(support>.999)
    avg,weights=structural.average(vol,[coords]*4,32)
    np.testing.assert_allclose(avg,crop)
    assert weights.min()==4
    delta,corr=structural.recenter_suggestion(crop,crop,2)
    assert np.all(delta==0) and corr>.999
    for name,array in (("experimental_density_crop",crop),("preview_average",avg)):
        with mrcfile.new(out/(name+".mrc")) as f:f.set_data(array);f.voxel_size=display_apix
    report=dict(dataset="EMPIAR-10064 subtomo2Chimera public fixture",particles=len(parts),
        exported=len(indices),coordinate_apix=coordinate_apix,display_apix=display_apix,
        compared_matrices=len(rotations),max_matrix_component_error=max_rot,
        max_translation_error_A=max_trans,experimental_average_shape=list(vol.shape),
        self_correlation=float(corr),star_columns=len(tab.columns),
        actual_tomogram_used=False)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("REAL RELION FIXTURE",json.dumps(report),flush=True)

if __name__=="__main__":main()
