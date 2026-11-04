from pathlib import Path
import json
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
core=pytest.importorskip('skyisle_gen._core')


def config():
    return core.make_config(dict(num={'rivers.bands':2,'rivers.snow_t_c':.5,
        'rivers.melt_t_c':0.,'rivers.ddf_mm':3.,'rivers.quick_min_days':.5,
        'hydro.reach_manning_n':.035,'surface.slide_cohesion_kpa':15.,
        'surface.slide_friction_deg':38.,'surface.rho_rock':2700.},
        vec={'water.recession_days':[60.,15.,30.,15.,30.]}))


def source_fields():
    shape=(1,4)
    return dict(height=np.array([[0.,.2,1.,-.1]]),rain_mm=np.full(shape,1000.),
        runoff_mm=np.full(shape,400.),pet_mm=np.full(shape,500.),bfi=np.full(shape,.3),
        w_ch_m=np.ones(shape),island_id=np.zeros(shape,dtype=np.int16),
        lith=np.full(shape,2,dtype=np.uint8),recv_i=np.array([[0,0,0,-1]],dtype=np.int32),
        recv_j=np.array([[1,2,3,-1]],dtype=np.int32))


def test_source_grid_routes_lake_outflow_and_keeps_a_surface_budget():
    f=source_fields()
    basins=[dict(id=0,cells=[0,1],spill_z=1.,volume_m3=130.,q_catch_m3_y=1.,q_up_m3_y=0.)]
    weather=dict(rain_mm=[10.]*20,temp_c=[10.]*20,reference_temp_c=[10.]*336,
        climate_rain_mm=1000.,reference_height_m=1.,lapse_c_km=6.5,day_seconds=86400.,res_m=10.)
    r=core.watershed_season(f,basins,weather,config(),[3],[.001],0.)
    assert len(r['lakes'])==1
    assert np.allclose(r['surface_exit_m3'],r['station_flow_m3s'][0]*86400.,atol=1e-8)
    assert r['flow_receivers'].shape==f['height'].shape
    assert abs(r['residual_m3'])<1e-8


def test_source_profile_refines_existing_erosion_without_new_rock_volume():
    f=source_fields()
    f.update(surface_ground_m=np.full((1,4),100.),surface_fluvial_cut_m=np.ones((1,4)),
        surface_loose_m=np.full((1,4),.1),skel_top=np.zeros((1,4)),flowacc_km2=np.ones((1,4)))
    r=core.channel_shapes_from_source(f,[1],np.array([[1.,10.,20.]]),[.002],config(),
        dict(res_m=10.,x0_km=0.,y0_km=0.),64,61)
    assert r['status']==['complete']
    assert r['bed'].shape==(1,61)
    assert max(abs(r['errors'][0,:2]))<1e-7
    assert np.all(r['bed']>=r['rock'])
    assert r['position'][0,0]==pytest.approx(15.)


def test_real_bank_projection_retains_the_complete_source_erosion_budget():
    fixture=json.loads((Path(__file__).parent/'fixtures/source-bank-projection.json').read_text(encoding='utf-8'))
    flow=np.repeat(fixture['flow_bin_means'],fixture['flow_bin_counts']).tolist()
    result=core.channel_shape_budget(fixture['params'],flow,128,61)
    assert result['status']=='complete'
    assert abs(result['rock_area_residual_m2'])<1e-7
    assert abs(result['ground_area_residual_m2'])<1e-7
    assert result['max_slope_excess']<1e-7


def test_loft_and_game_sampler_preserve_a_measured_section_across_grid_faces():
    h=np.array([[10.,10.,10.],[10.,11.,10.],[10.,10.,10.]])
    ids=np.zeros(h.shape,dtype=np.int16)
    x=[-4.,-2.,0.,2.,4.]
    rows=[]
    for cx in (4.,14.):
        bg=core.source_grid_samples(h,ids,[(10.+v)/10. for v in x],[cx/10.]*5,[0]*5,True,True)
        rows.append(dict(cell=3,cx=cx,cz=10.,nx=0.,nz=1.,x=x,background=bg,
                         bed=(np.array(bg)+np.array([0.,0.,-2.,0.,0.])).tolist()))
    f=core.watershed_geometry_faces(h,ids,0.,0.,10.,rows,[[0,1]],[10.,10.])
    assert len(f)>0
    probes=np.array([[cx,10.+v,0.] for cx in (4.,14.) for v in x])
    r=core.watershed_geometry_probe(h,ids,0.,0.,10.,f,probes)
    assert np.max(abs(r[:,0]-np.array([p['bed'] for p in rows]).ravel()))<1e-8
    assert np.max(abs(r[:,1]-10.))<1e-8


def test_loft_cannot_cut_the_accepted_lake_control_volume():
    h=np.full((3,3),10.);ids=np.zeros(h.shape,dtype=np.int16)
    river=[0.,1.,0.,0.,0.,20.,10.,0.,0.,20.,0.,10.,0.,20.]
    lake=[0.,2.,2.,2.,10.,12.,8.,2.,10.,12.,2.,8.,10.,12.]
    raw=np.array([river,lake]);protected=core.watershed_protect_lakes(raw)
    q=np.array([[3.,3.,0.],[1.,1.,0.]])
    result=core.watershed_geometry_probe(h,ids,0.,0.,10.,protected,q)
    assert result[0,0]==pytest.approx(10.)
    assert result[0,1]==pytest.approx(12.)
    assert result[1,0]==pytest.approx(0.)
    vertices=protected[:,2:].reshape(-1,3,4)
    area=abs((vertices[:,1,0]-vertices[:,0,0])*(vertices[:,2,1]-vertices[:,0,1])-
             (vertices[:,1,1]-vertices[:,0,1])*(vertices[:,2,0]-vertices[:,0,0]))/2
    assert sum(area)==pytest.approx(50.)


def test_no_concentrated_slot_from_a_zero_normal_flow_slope():
    fixture=json.loads((Path(__file__).parent/'fixtures/source-bank-projection.json').read_text(encoding='utf-8'))
    params=dict(fixture['params'],slope=0.)
    result=core.channel_shape_budget(params,[1.]*10,128,61)
    assert result['status']=='uniform_historical_budget_no_positive_slope'
    assert result['bed']==pytest.approx(params['background'])
