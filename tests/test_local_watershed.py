from pathlib import Path
import copy,sys,tomllib
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from skyisle_gen import _core
from skyisle_gen.island.engine import flat_config

def fixture(refinement):
    shape=(7,7);r,c=np.indices(shape);h=100.+3*c-2*r
    initial=dict(height=h,island_id=np.zeros(shape,dtype=np.int16),strat_top=np.full(shape,200.),
        skel_top=np.zeros(shape),loose0_m=np.full(shape,.4),runoff_mm=np.full(shape,400.),
        rain_mm=np.full(shape,1000.),pet_mm=np.full(shape,500.),bfi=np.full(shape,.3))
    refine=np.zeros(shape,dtype=np.uint8);refine[3,:]=1
    layer=dict(t_cap=0.,t_sed=0.,t_gab=1000.,bed_lime=100.,bed_marl=100.,bed_phase=0.,scale=1.,exhume=0.)
    return _core.local_mesh_create(initial,dict(refine=refine),layer,0,refinement,dict(res_m=100.,x0_km=0.,y0_km=0.))

def config():
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c=copy.deepcopy(c);c['surface'].update(window_yr=1000.,dt_yr=100.,slide_return_yr=0.)
    return _core.make_config(flat_config(c))

def test_refinement_preserves_initial_surface_and_solid_inventory():
    for refinement in (1,2,4):
        m=fixture(refinement);s=m.state();nodes=s['nodes'];area=nodes[:,6]
        assert sum(area)==pytest.approx(600.*600.,abs=1e-6)
        assert np.dot(area,nodes[:,2]+nodes[:,3])==pytest.approx(600.*600.*103.,abs=1e-6)
        assert np.dot(area,nodes[:,3])==pytest.approx(600.*600.*.4,abs=1e-7)
        restored=_core.local_mesh_restore(s)
        assert np.array_equal(restored.state()['nodes'],nodes)
        assert np.array_equal(restored.state()['triangles'],s['triangles'])

def test_evolved_mesh_closes_solid_and_actual_triangle_geometry():
    m=fixture(2);before=m.state()['nodes'];ledger=m.evolve(config(),42,None);after=m.state()['nodes']
    assert ledger['years']==pytest.approx(1000.)
    assert ledger['fluvial']>0
    assert ledger['max_iteration_error']<.001
    assert abs(ledger['residual'])<1e-6
    assert abs(ledger['rock0']-ledger['rock1']-ledger['fluvial']-ledger['weather']-ledger['failed'])<1e-6
    assert abs(ledger['geometry_rock_error'])<1e-6
    assert abs(ledger['geometry_soil_error'])<1e-6
    assert ledger['max_local_fluvial_residual_m3']<1e-6
    assert ledger['max_step_solid_residual_m3']<1e-6
    assert np.array_equal(before[before[:,12]>0,2:4],after[after[:,12]>0,2:4])
    assert np.all(after[:,3]>=0)
    assert np.all(after[:,2]>=after[:,5])

def water_config():
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['hydro']['stream_min_km2']=0.
    return _core.make_config(flat_config(c))

def forcing(days=8):
    return dict(rain_mm=[15.]*days,temp_c=[10.]*days,reference_temp_c=[10.]*336,
        climate_rain_mm=1000.,reference_height_m=100.,lapse_c_km=6.5,day_seconds=86400.,evaluation_start_day=0,seep_m_day=[0.]*6)

def test_shared_river_lake_storage_keeps_water_at_rest_and_mesh_volume():
    m=fixture(2);s=m.state();x=s['nodes'][:,0];z=s['nodes'][:,1]
    h=100.+.0008*((x-350.)**2+(z-350.)**2)
    s['nodes'][:,2]=h;s['nodes'][:,3]=0;s['nodes'][:,7:10]=0
    m=_core.local_mesh_restore(s);w=forcing(3);w['rain_mm']=[0.]*3;w['initial_level_z']=110.
    result=m.water(w,water_config(),[2],max_step_seconds=86400.)
    assert result['initial']>0
    assert result['final']==pytest.approx(result['initial'],abs=1e-6)
    assert result['outlet']<1e-8
    assert abs(result['residual'])<1e-6
    faces=m.geometry(result['stages'][0]);wet=_core.watershed_wet_faces(faces)[:,2:].reshape(-1,3,4)
    a,b,c=wet[:,0],wet[:,1],wet[:,2]
    area=abs((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))*.5
    volume=sum(area*np.mean(wet[:,:,3]-wet[:,:,2],axis=1))
    assert volume==pytest.approx(result['final'],abs=1e-6)

def test_routed_runoff_evaporation_and_storage_are_one_budget():
    m=fixture(1);r=m.water(forcing(6),water_config(),[5],max_step_seconds=21600.)
    assert r['input']>0 and r['outlet']>0
    assert abs(r['residual'])<1e-5
    assert np.all(r['total_storage']>=0)
    assert r['max_surface_jump']<.001

def test_wet_lake_accepts_a_precipitation_pulse_without_resetting_storage():
    m=fixture(1);s=m.state();x=s['nodes'][:,0];z=s['nodes'][:,1]
    s['nodes'][:,2]=100.+.0008*((x-350.)**2+(z-350.)**2);s['nodes'][:,3]=0;s['nodes'][:,7]=0;s['nodes'][:,9]=0
    m=_core.local_mesh_restore(s);w=forcing(3);w['initial_level_z']=110.
    r=m.water(w,water_config(),[0,2],max_step_seconds=21600.)
    assert r['final']>r['initial']
    assert r['final']-r['initial']==pytest.approx(r['input'],abs=1e-5)
    assert r['outlet']<1e-8
    assert abs(r['residual'])<1e-5
    assert r['max_surface_jump']<.001


def test_dry_front_and_shared_inventory_are_invariant_to_elevation_datum():
    results=[]
    for datum in (0., 10000.):
        m=fixture(2);s=m.state();s['nodes'][:,2]+=datum
        s['nodes'][:,4:6]+=datum
        m=_core.local_mesh_restore(s);w=forcing(3)
        w['reference_height_m']+=datum
        r=m.water(w,water_config(),[2],max_step_seconds=21600.)
        assert abs(r['residual'])<1e-5
        assert r['max_surface_jump']<.001
        results.append(r)
    assert results[0]['final']==pytest.approx(results[1]['final'],rel=2e-7,abs=1e-5)
    assert results[0]['outlet']==pytest.approx(results[1]['outlet'],rel=2e-7,abs=1e-5)


def test_restart_preserves_inventory_and_forcing_history():
    m=fixture(1);w=forcing(6)
    saved={}
    def frame(day,stage,volume,active,step):
        if day==2:saved.update(active=active.tolist(),step=step)
    full=m.water(w,water_config(),[2,5],max_step_seconds=21600.,day_frame=frame)
    w['start_day']=3;w['initial_volumes']=np.array(full['volumes'][0])
    w['initial_active']=saved['active'];w['initial_step_seconds']=saved['step']
    restart=m.water(w,water_config(),[5],max_step_seconds=21600.)
    assert restart['initial']==pytest.approx(full['total_storage'][2],abs=1e-6)
    assert restart['final']==pytest.approx(full['final'],rel=1e-7,abs=1e-6)
    assert abs(restart['residual'])<1e-5


def test_almost_level_lake_does_not_lose_the_best_representable_root():
    m=fixture(2);s=m.state();x=s['nodes'][:,0];z=s['nodes'][:,1]
    s['nodes'][:,2]=10100.+.0008*((x-350.)**2+(z-350.)**2)
    s['nodes'][:,3]=0;s['nodes'][:,7:10]=0
    m=_core.local_mesh_restore(s);w=forcing(1);w['rain_mm']=[0.];w['initial_level_z']=10110.
    base=m.water(w,water_config(),[0],max_step_seconds=86400.)
    w.pop('initial_level_z');vol=np.array(base['volumes'][0]);w['initial_volumes']=vol*(1+1e-12*np.sin(np.arange(len(vol))))
    r=m.water(w,water_config(),[0],max_step_seconds=86400.)
    assert abs(r['residual'])<1e-6
    assert r['final']==pytest.approx(r['initial'],abs=1e-6)
    assert r['max_surface_jump']<1e-6
    assert r['retries']==0
