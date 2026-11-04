"""Seasonal reservoir state is shared by lake chains and explicit losses."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
core=pytest.importorskip('skyisle_gen._core')


def test_serial_lakes_do_not_duplicate_upstream_outflow():
    geometry=[dict(floor_z=[0.,.2],cell_m2=100.,spill_z=1.,outlet_width_m=1.,down=1),
              dict(floor_z=[-1.,-.2],cell_m2=200.,spill_z=0.,outlet_width_m=2.,down=-1)]
    def forcing(q):
        return dict(inflow_m3=[q]*30,rain_m=[.01]*30,pet_m=[.003]*30,
                    land_runoff_m=[.004]*30,seep_m=[.002]*30)
    result=core.lake_storage_network(geometry,[forcing(100),forcing(0)],[0.,0.],86400.)
    assert abs(result['residual_m3'])<1e-7
    first,second=result['lakes']
    assert second['inflow_m3']>=first['outlet_m3']
    assert result['external_outlet_m3']==pytest.approx(second['outlet_m3'])
    assert result['seep_m3']>0
    assert all(np.all(np.array(l['volume_m3'])>=0) for l in result['lakes'])


def test_no_arbitrary_water_in_a_dry_basin():
    g=[dict(floor_z=[0.],cell_m2=100.,spill_z=1.,outlet_width_m=1.,down=-1)]
    f=[dict(inflow_m3=[0.]*10,rain_m=[0.]*10,pet_m=[.01]*10,
            land_runoff_m=[0.]*10,seep_m=[.02]*10)]
    result=core.lake_storage_network(g,f,[0.],86400.)
    assert max(result['lakes'][0]['volume_m3'])<1e-15
    assert abs(result['residual_m3'])<1e-10


def test_exact_triangle_capacity_and_flat_bed_drying():
    # Right triangle A=6, z=(0,1,2): below 1m the wet area is 3*h².
    r=core.lake_geometry_state([[0.,1.,2.,6.]],3.,.5)
    assert r['area_m2']==pytest.approx(.75)
    assert r['volume_m3']==pytest.approx(.125)
    assert core.lake_geometry_state([[0.,1.,2.,6.]],3.,3.)['volume_m3']==pytest.approx(12.)
    r=core.lake_geometry_state([[0.,1.,2.,6.]],3.,1.5)
    assert r['area_m2']==pytest.approx(5.25)
    assert r['volume_m3']==pytest.approx(3.125)
    g=[dict(floor_z=[],cell_m2=0.,spill_z=1.,outlet_width_m=1.,down=-1,
            triangles=[[0.,0.,0.,100.]])]
    f=[dict(inflow_m3=[0.]*10,rain_m=[0.]*10,pet_m=[1.]*10,
            land_runoff_m=[0.]*10,seep_m=[1.]*10)]
    dry=core.lake_storage_network(g,f,[.1],86400.)
    assert max(dry['lakes'][0]['volume_m3'])==0
    assert dry['evaporation_m3']+dry['seep_m3']==pytest.approx(.1)
    assert abs(dry['residual_m3'])<1e-10
