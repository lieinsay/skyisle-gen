from pathlib import Path
import copy,sys,tomllib
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from skyisle_gen import _core
from skyisle_gen.island.engine import flat_config

def fixture(refinement,height=None,levels=None,column_shift=None):
    shape=(7,7);r,c=np.indices(shape);h=100.+3*c-2*r if height is None else np.asarray(height)
    initial=dict(height=h,island_id=np.zeros(shape,dtype=np.int16),strat_top=np.full(shape,200.),
        skel_top=np.zeros(shape),loose0_m=np.full(shape,.4),runoff_mm=np.full(shape,400.),
        rain_mm=np.full(shape,1000.),pet_mm=np.full(shape,500.),bfi=np.full(shape,.3))
    refine=np.zeros(shape,dtype=np.uint8);refine[3,:]=1
    layer=dict(t_cap=0.,t_sed=0.,t_gab=1000.,bed_lime=100.,bed_marl=100.,bed_phase=0.,scale=1.,exhume=0.)
    pilot=dict(refine=refine) if levels is None else dict(levels=levels)
    if column_shift is not None:initial['column_shift_m']=column_shift
    return _core.local_mesh_create(initial,pilot,layer,0,refinement,dict(res_m=100.,x0_km=0.,y0_km=0.)).hydraulic_mesh()


def test_registered_rock_correction_keeps_observations_when_simulation_grid_changes():
    def solid(res):
        s=fixture(res,levels=np.full((6,6),res,dtype=np.uint8)).state()
        s['hydraulic']=False
        return _core.local_mesh_restore(s)
    reference=solid(2);s=reference.state();v=s['nodes']
    d=np.maximum(0.,1.-np.linalg.norm(v[:,:2]-[350.,350.],axis=1)/80.)*3.
    d-=np.maximum(0.,1.-np.linalg.norm(v[:,:2]-[450.,350.],axis=1)/80.)*3.
    for res in (2,4,8):
        target=solid(res);before=target.state()['nodes'].copy()
        report=target.apply_registered_rock(reference,d)
        after=target.state()['nodes'];change=after[:,2]-before[:,2]
        lookup={tuple(p):i for i,p in enumerate(after[:,:2])}
        np.testing.assert_allclose(change[[lookup[tuple(p)] for p in v[:,:2]]],d,atol=1e-10)
        np.testing.assert_array_equal(after[:,3:],before[:,3:])
        assert abs(change@after[:,6]-d@v[:,6])<1e-6
        assert report['max_native_volume_error_m3']<1e-6
    with pytest.raises(ValueError):solid(4).apply_registered_rock(reference,d[:-1])

def test_registered_outcrops_survive_an_adaptive_transition_and_reject_lossy_coarsening():
    def solid(levels):
        state=fixture(int(levels.max()),levels=levels).state()
        state['hydraulic']=False
        return _core.local_mesh_restore(state)
    levels=np.ones((6,6),np.uint8);levels[2:4,2:4]=4
    reference=solid(levels);points=reference.state()['nodes']
    delta=np.sin(points[:,0]/55.)*np.cos(points[:,1]/63.);delta[points[:,12]>0]=0.
    fine=solid(np.maximum(levels,2));before=fine.state()['nodes']
    transfer=fine.apply_registered_rock(reference,delta)
    after=fine.state()['nodes']
    assert transfer['adjusted_quads']>0 and transfer['max_native_volume_error_m3']<1e-7
    lookup={tuple(p):i for i,p in enumerate(after[:,:2])}
    shared=[(i,lookup[tuple(p)]) for i,p in enumerate(points[:,:2]) if tuple(p) in lookup]
    i,j=np.array(shared).T
    np.testing.assert_allclose(after[j,2]-before[j,2],delta[i],rtol=0.,atol=1e-10)
    np.testing.assert_array_equal(before[:,3:],after[:,3:])
    coarse=solid(np.ones_like(levels));original=coarse.state()['nodes']
    with pytest.raises(ValueError):coarse.apply_registered_rock(reference,delta)
    np.testing.assert_array_equal(coarse.state()['nodes'],original)

def config():
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c=copy.deepcopy(c);c['surface'].update(window_yr=1000.,dt_yr=100.,slide_return_yr=0.)
    return _core.make_config(flat_config(c))


def test_growing_fold_transports_rock_contacts_and_keeps_the_finite_budget():
    mesh=fixture(2)
    before=mesh.state()['nodes']
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:
        settings=tomllib.load(stream)['island']
    settings['surface'].update(window_yr=20.,dt_yr=.5,slide_return_yr=0.,
        k_ref=0.,soil_p0_m_yr=0.,creep_d_m2_yr=0.,karst=False)
    options=flat_config(settings)
    shift=0.01*(before[:,0]-np.average(before[:,0],weights=before[:,6]))
    options['num']['local.fold_growth_years']=10.
    options['vec']['local.fold_displacement_m']=(shift+1.).tolist()
    with pytest.raises(ValueError,match='mean elevation'):
        mesh.evolve(_core.make_config(options),42)
    options['vec']['local.fold_displacement_m']=shift.tolist()
    seen=[]
    def observe(step,years):
        if 0<years<10:
            ratio=years/10.-1.
            for column in (2,4,5):
                np.testing.assert_allclose(mesh.state()['nodes'][:,column]-before[:,column],ratio*shift,rtol=0.,atol=1e-9)
            seen.append(years)
    result=mesh.evolve(_core.make_config(options),42,observe)
    after=mesh.state()['nodes']
    assert seen
    for column in (2,4,5):np.testing.assert_allclose(after[:,column],before[:,column],rtol=0.,atol=1e-9)
    np.testing.assert_allclose(after[:,3],before[:,3],atol=1e-9)
    assert result['structural_fraction']==1 and abs(result['structural_shift_integral_m3'])<1e-6


def test_refinement_samples_inherited_displacement_once_for_all_contacts():
    row,col=np.indices((7,7))
    height=125.+20*((row+col)%2)
    shift=np.where((row%2)==(col%2),-43.,12.)
    before=fixture(4,height).state()['nodes'];after=fixture(4,height,column_shift=shift).state()['nodes']
    for column in (4,5):
        np.testing.assert_allclose(after[:,column]-before[:,column],after[:,2]-before[:,2],rtol=0,atol=1e-9)
    np.testing.assert_array_equal(before[:,3],after[:,3])
    with pytest.raises(ValueError,match='source dimensions'):
        fixture(4,height,column_shift=shift[:-1])

def test_refinement_preserves_initial_surface_and_solid_inventory():
    for refinement in (1,2,3,4,8,16):
        m=fixture(refinement);s=m.state();nodes=s['nodes'];area=nodes[:,6]
        assert sum(area)==pytest.approx(600.*600.,abs=1e-6)
        assert np.dot(area,nodes[:,2]+nodes[:,3])==pytest.approx(600.*600.*103.,abs=1e-6)
        assert np.dot(area,nodes[:,3])==pytest.approx(600.*600.*.4,abs=1e-7)
        restored=_core.local_mesh_restore(s)
        assert np.array_equal(restored.state()['nodes'],nodes)
        assert np.array_equal(restored.state()['triangles'],s['triangles'])


def test_nonplanar_initial_surface_is_identical_across_local_refinement():
    r,c=np.indices((7,7));height=100.+3*c-2*r+8*np.sin(.7*r)*np.cos(.9*c)
    q=np.array([[x,z,0.] for x in np.linspace(55.,645.,11) for z in np.linspace(55.,645.,11)],dtype=np.float64)
    samples=[];inventories=[]
    for refinement in (1,2,3,4,8,16):
        mesh=fixture(refinement,height);state=mesh.state();nodes=state['nodes']
        samples.append(_core.watershed_geometry_probe(np.ascontiguousarray(height),np.zeros((7,7),dtype=np.int16),50.,50.,100.,mesh.geometry([]),q)[:,0])
        inventories.append(np.dot(nodes[:,6],nodes[:,2]+(1-state['porosity'])*nodes[:,3]))
    for sample,inventory in zip(samples[1:],inventories[1:]):
        assert np.max(abs(sample-samples[0]))<1e-9
        assert inventory==pytest.approx(inventories[0],abs=1e-6)


def test_reach_ownership_covers_real_area_once_at_different_station_spacings():
    mesh=fixture(4);node_area=mesh.state()['nodes'][:,6]
    for spacing in (10,20):
        s=np.arange(0,201,spacing).tolist();centers=[[200+t,350.] for t in s]
        owned=mesh.reach_ownership(centers,s,[-20.,0.,20.],1.)
        assert len(owned['offsets'])==3*len(s)+1
        assert owned['offsets'][-1]==len(owned['vertices'])==len(owned['area_m2'])
        assert np.all(owned['area_m2']>0)
        integral=np.bincount(owned['vertices'],weights=owned['area_m2'],minlength=len(node_area))
        assert np.all(integral<=node_area+1e-7)
        assert integral.sum()==pytest.approx(200.*40.,rel=.006)


def test_coarser_water_preserves_source_bed_registered_cells_and_separate_pockets():
    original=fixture(4,levels=np.full((6,6),4,np.uint8));s=original.state();xy=s['nodes'][:,:2]
    protected=int(s['cell_metrics'][0,3]);portal=int(np.argmin(np.linalg.norm(xy-[175.,175.],axis=1)))
    m=original.coarsen_water(100.,[protected],[portal]);v=m.state()
    assert len(v['cell_metrics'])<len(s['cell_metrics'])
    assert np.array_equal(s['nodes'],v['nodes']) and np.array_equal(s['triangles'][:,:3],v['triangles'][:,:3])
    np.testing.assert_allclose(s['cell_metrics'][:,2].sum(),v['cell_metrics'][:,2].sum())
    assert sum(v['cell_metrics'][:,3]==protected)==sum(s['cell_metrics'][:,3]==protected)
    np.testing.assert_array_equal(original.geometry([105.]*len(s['cell_metrics'])),m.geometry([105.]*len(v['cell_metrics'])))
    s['nodes'][:,2]=110.;s['nodes'][:,3]=0.
    for pt in ([263.,263.],[337.,337.]):s['nodes'][np.argmin(np.linalg.norm(xy-pt,axis=1)),2]=95.
    native=_core.local_mesh_restore(s);joined=native.coarsen_water(100.,[],[]).state();tri=joined['triangles'];bed=joined['nodes'][:,2]
    left,right=np.flatnonzero(bed==95.)
    assert not set(tri[np.any(tri[:,:3]==left,axis=1),3])&set(tri[np.any(tri[:,:3]==right,axis=1),3])


def test_projection_preserves_evolved_material_and_each_groundwater_source_footprint():
    raw=fixture(1).state();raw['hydraulic']=False;n=raw['nodes'];n[:,2]=100.+.04*n[:,0]+.65*np.sin(n[:,1]/28.)
    n[:,3]=.3+.001*n[:,0]+.12*np.cos(n[:,0]/31.);source=_core.local_mesh_restore(raw)
    state=fixture(4,levels=np.full((6,6),4,np.uint8)).state();state['hydraulic']=False;target=_core.local_mesh_restore(state)
    mapping=target.project_terrain(source);s=target.state();ids=mapping['vertices'];w=mapping['weights']
    assert np.max(abs(w.sum(axis=1)-1))<1e-12 and np.all(w>=0)
    np.testing.assert_allclose(s['nodes'][:,2:4],np.sum(n[ids,2:4]*w[:,:,None],axis=1),rtol=0,atol=1e-10)
    assert mapping['max_quad_rock_error_m3']<1e-7 and mapping['max_quad_soil_error_m3']<1e-7
    cover=(n[:,0]>=300.)&(n[:,1]<400.);part=np.sum(w*cover[ids],axis=1);soil=np.sum(w*cover[ids]*n[ids,3],axis=1)
    records=[];weather=dict(forcing(1),moment_day=0,moment_seconds=1.,duration_seconds=1.,source_passages=True)
    for mesh,mask,extra in ((source,cover,{}),(target,part>0,dict(covered_weights=part[part>0].tolist(),covered_soil_per_area=soil[part>0].tolist()))):
        xy=mesh.state()['nodes'][:,:2];a=int(np.argmin(np.linalg.norm(xy-[450,350],axis=1)));b=int(np.argmin(np.linalg.norm(xy-[150,350],axis=1)))
        p=dict(inlet_node=a,spring_node=b,mapped_length_m=400.,side_m=1.,manning_n=.035,covered_flux_m_s=6.5e-6,specific_yield=.2,ground_speed_m_s=.06,covered_nodes=np.flatnonzero(mask).tolist(),**extra)
        result=mesh.hydraulic_mesh([a,b]).water(dict(weather,finite_pipes=[p]),water_config(),[],max_step_seconds=1.)
        records.append(result['finite_pipes'][0])
    for key in ('recharge_area_m2','capacity_m3'):assert records[0][key]==pytest.approx(records[1][key],rel=1e-12)


def test_terrain_projection_checks_every_fine_parent_and_rejects_a_coarsening():
    parent=fixture(2,levels=np.full((6,6),2,np.uint8)).state();parent['hydraulic']=False
    n=parent['nodes'];n[:,2]+=np.sin(n[:,0]/17)*np.cos(n[:,1]/29);source=_core.local_mesh_restore(parent)
    finer=fixture(4,levels=np.full((6,6),4,np.uint8)).state();finer['hydraulic']=False;fine=_core.local_mesh_restore(finer)
    result=fine.project_terrain(source);assert result['max_quad_rock_error_m3']<1e-7
    before=source.state()['nodes'].copy()
    with pytest.raises(ValueError,match='crosses a parent triangle'):
        source.project_terrain(fine)
    np.testing.assert_array_equal(source.state()['nodes'],before)


def test_mixed_quad_levels_preserve_source_surface_stock_and_shared_edges():
    levels=np.ones((6,6),dtype=np.uint8);levels[1,1]=16;levels[1,2]=2;levels[2,1]=4;levels[3,1]=8
    r,c=np.indices((7,7));height=100.+3*c-2*r+8*np.sin(.7*r)*np.cos(.9*c)
    meshes=[fixture(1,height),fixture(16,height,levels)];q=np.array([[x,z,0.] for x in np.linspace(55.,645.,11) for z in np.linspace(55.,645.,11)])
    probes=[_core.watershed_geometry_probe(np.ascontiguousarray(height),np.zeros((7,7),dtype=np.int16),50.,50.,100.,mesh.geometry([]),q)[:,0] for mesh in meshes]
    assert np.max(abs(probes[0]-probes[1]))<1e-9
    states=[mesh.state() for mesh in meshes]
    for index in (2,3):assert np.dot(states[0]['nodes'][:,6],states[0]['nodes'][:,index])==pytest.approx(np.dot(states[1]['nodes'][:,6],states[1]['nodes'][:,index]),abs=1e-6)
    state=states[1];tri=state['triangles'][:,:3];edges=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1);unique,counts=np.unique(edges,axis=0,return_counts=True)
    assert np.all((counts==1)|(counts==2))
    boundary=state['nodes'][unique[counts==1],:2]
    assert np.all(np.any(np.all(boundary==50.,axis=1)|np.all(boundary==650.,axis=1),axis=1))
    ledger=meshes[1].evolve(config(),42)
    assert abs(ledger['residual'])<1e-6 and ledger['max_local_fluvial_residual_m3']<1e-6


@pytest.mark.parametrize('levels',[np.ones((7,7),dtype=np.uint8),np.ones((6,6),dtype=float),np.full((6,6),3,dtype=np.uint8),np.full((6,6),32,dtype=np.uint8)])
def test_mixed_quad_levels_reject_invalid_geometry_hints(levels):
    with pytest.raises(ValueError):fixture(16,levels=levels)


def test_64_way_quad_preserves_the_native_area_and_elevations():
    levels = np.ones((6,6), dtype=np.uint8)
    levels[2,3] = 64
    base = fixture(1).state()['nodes']
    mesh = fixture(64, levels=levels).state()
    nodes = mesh['nodes']
    assert np.sum(nodes[:,6]) == pytest.approx(np.sum(base[:,6]),abs=1e-7)
    assert np.dot(nodes[:,6],nodes[:,2]+nodes[:,3]) == pytest.approx(np.dot(base[:,6],base[:,2]+base[:,3]),abs=1e-6)


def test_terrain_routing_inspection_is_read_only_and_ordered():
    mesh=fixture(2);before=mesh.state();route=mesh.routing();after=mesh.state();receiver=np.asarray(route['receiver']);filled=np.asarray(route['filled'])
    assert np.array_equal(before['nodes'],after['nodes']) and np.array_equal(before['triangles'],after['triangles'])
    assert sorted(route['order'])==list(range(len(before['nodes'])))
    interior=np.flatnonzero(receiver>=0)
    assert np.all(filled[receiver[interior]]<filled[interior])
    assert np.all(np.asarray(route['annual_water_m3'])>=0)


def test_readonly_depression_uses_the_exact_open_escape_saddle():
    mesh=fixture(2);state=mesh.state();n=state['nodes'];n[:,2]=100.+.0001*np.sum((n[:,:2]-350.)**2,axis=1);n[:,3]=0.;mesh=_core.local_mesh_restore(state);before=mesh.state();at=int(np.argmin(np.sum((n[:,:2]-350.)**2,axis=1)))
    depression=mesh.depression_at(at);after=mesh.state()
    assert depression['bottom_m']==100. and depression['spill_level_m']==109.
    assert at in depression['nodes'] and np.all(n[depression['nodes'],2]<109.)
    assert not np.any(n[depression['nodes'],12])
    assert np.array_equal(before['nodes'],after['nodes']) and np.array_equal(before['triangles'],after['triangles'])
    state['nodes'][:,2]=100.;flat=_core.local_mesh_restore(state).depression_at(at)
    assert flat['spill_level_m']==flat['bottom_m']==100. and len(flat['nodes'])==0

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


def test_karst_trap_stays_below_updated_senders_and_passes_surplus_once():
    r,c=np.indices((7,7));mesh=fixture(4,100.+.01*c+20.*np.maximum(c-3,0));state=mesh.state();state['nodes'][:,3]=0.;mesh=_core.local_mesh_restore(state)
    water=np.asarray(mesh.routing()['annual_water_m3'])/state['nodes'][:,6];water[(state['nodes'][:,12]>0)|(state['nodes'][:,0]>300.)]=-1;at=int(np.argmax(water))
    state['strat']['t_sed']=200.;state['nodes'][:,4]=state['nodes'][:,2]+150.;state['nodes'][at,4]=state['nodes'][at,2]+50.
    mesh=_core.local_mesh_restore(state);assert mesh.node_lith()[at]==1;senders=np.flatnonzero(np.asarray(mesh.routing()['receiver'])==at);assert len(senders)>0
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['surface'].update(window_yr=500.,dt_yr=500.,karst=True,slide_return_yr=0.,creep_d_m2_yr=0.,soil_p0_m_yr=0.,lime_c_kg_m3=0.)
    ledger=mesh.evolve(_core.make_config(flat_config(c)),42);after=mesh.state()['nodes'];ground=after[:,2]+after[:,3]
    assert ground[at]<=float(np.min(ground[senders]))+1e-8
    assert abs(ledger['residual'])<1e-6 and ledger['karst_cap_bypass_solid_m3']>0
    assert ledger['karst_in_solid_m3']==pytest.approx(ledger['karst_deposited_solid_m3']+ledger['karst_out_solid_m3'],abs=1e-6)
    assert ledger['karst_out_solid_m3']==pytest.approx(.5*ledger['karst_in_solid_m3']+ledger['karst_cap_bypass_solid_m3'],abs=1e-6)
    assert np.all(after[:,3]>=0) and np.all(after[:,2]>=after[:,5])


def test_fluvial_exposure_of_losing_limestone_limits_the_actual_rock_stock():
    mesh=fixture(4);state=mesh.state();state['nodes'][:,3]=0.;state['strat']['t_sed']=400.;state['nodes'][:,4]=state['nodes'][:,2]+199.999;mesh=_core.local_mesh_restore(state);before=mesh.state()['nodes'];contact=before[:,4]-200.
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['surface'].update(window_yr=500.,dt_yr=500.,karst=True,slide_return_yr=0.,creep_d_m2_yr=0.,soil_p0_m_yr=0.,lime_c_kg_m3=0.)
    ledger=mesh.evolve(_core.make_config(flat_config(c)),42);after=mesh.state()['nodes']
    assert np.all(after[:,2]>=contact-1e-10) and ledger['fluvial_losing_layer_stop_events']>0
    assert np.any(mesh.node_lith()==1) and abs(ledger['residual'])<1e-6


def test_rock_floor_clipping_recomputes_deposition_from_actual_erosion():
    mesh=fixture(4);state=mesh.state();state['nodes'][:,3]=0.;state['nodes'][:,5]=state['nodes'][:,2]-1e-5;mesh=_core.local_mesh_restore(state)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['surface'].update(window_yr=500.,dt_yr=500.,karst=False,slide_return_yr=0.,creep_d_m2_yr=0.,soil_p0_m_yr=0.,lime_c_kg_m3=0.)
    ledger=mesh.evolve(_core.make_config(flat_config(c)),42);after=mesh.state()['nodes']
    assert ledger['bed_out']>0 and np.all(after[:,2]>=after[:,5]) and np.all(after[:,3]>=0)
    assert abs(ledger['residual'])<1e-6 and ledger['max_local_fluvial_residual_m3']<1e-6

def water_config():
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['hydro']['stream_min_km2']=0.
    return _core.make_config(flat_config(c))


def test_empty_extra_surface_controls_do_not_move_catchment_runoff():
    mesh=fixture(1);state=mesh.state();state['nodes'][:,9]=0.;mesh=_core.local_mesh_restore(state)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['hydro']['stream_min_km2']=.3
    cfg=_core.make_config(flat_config(c))
    # Same terrain, weather and empty physical inventory; only the numerical
    # dry-control initialization differs. This is not a new runoff source.
    weather=dict(rain_mm=[10.],temp_c=[20.],reference_temp_c=[20.]*336,
        climate_rain_mm=1000.,reference_height_m=100.,lapse_c_km=0.,
        day_seconds=3600.,evaluation_start_day=0,seep_m_day=[0.]*6,
        resolve_surface=False)
    sparse=mesh.water(weather,cfg,[0],max_step_seconds=300.)
    extra=mesh.water(dict(weather,initial_active=list(range(len(state['cell_metrics'])))),cfg,[0],max_step_seconds=300.)
    full=mesh.water(dict(weather,resolve_surface=True),cfg,[0],max_step_seconds=300.)
    for result in (extra,full):
        np.testing.assert_array_equal(result['runoff_inlet'],sparse['runoff_inlet'])
        for key in ('input_m3','exit_m3','total_storage','volumes'):
            np.testing.assert_allclose(result[key],sparse[key],rtol=1e-9,atol=1e-6)


def test_wetting_front_on_a_flat_floor_matches_the_full_storage_domain():
    mesh=fixture(1);state=mesh.state();nodes=state['nodes']
    # A level floor meets shallow sloping triangles at real high-altitude heads.
    nodes[:,2]=1207.0280157518002+np.maximum(nodes[:,0]-350.,0.)*1e-6
    nodes[:,3]=0.;nodes[:,7:10]=0.
    mesh=_core.local_mesh_restore(state)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:
        options=flat_config(tomllib.load(stream)['island'])
    options['num'].update({'watershed.direct_formation':2.,'hydro.stream_min_km2':1000.})
    cfg=_core.make_config(options)
    xy=state['cell_metrics'][:,:2];volume=np.zeros(len(xy));volume[np.argmin(((xy-[350.,350.])**2).sum(axis=1))]=100.
    w=forcing(1);w.update(rain_mm=[0.],initial_volumes=volume,day_seconds=60.,resolve_surface=False,source_passages=True)
    sparse=mesh.water(w,cfg,[0],max_step_seconds=5.)
    full=mesh.water(dict(w,resolve_surface=True),cfg,[0],max_step_seconds=5.)
    assert np.count_nonzero(np.asarray(full['volumes'][0])>1e-7)>1
    assert abs(sparse['residual'])<1e-8 and abs(full['residual'])<1e-8
    np.testing.assert_allclose(sparse['volumes'],full['volumes'],rtol=1e-9,atol=1e-7)


def test_block_linear_solver_recovers_independent_manufactured_directions():
    error=_core.local_water_block_linear_probe()
    assert error[2]==1 and error[0]<1e-11 and error[1]<1e-11


@pytest.mark.parametrize('blocks',[False,True])
def test_bounded_interval_keeps_actual_day_forcing_rates(blocks):
    r,c=np.indices((7,7));mesh=fixture(1,100.+((r-3)**2+(c-3)**2));state=mesh.state();state['nodes'][:,7]=0.;state['nodes'][:,9]=0.;mesh=_core.local_mesh_restore(state);count=len(state['cell_metrics'])
    def wet_area(head):
        wet=_core.watershed_wet_faces(mesh.geometry([head]*count))[:,2:].reshape(-1,3,4);a,b,c=wet[:,0],wet[:,1],wet[:,2]
        return float(np.sum(abs((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))*.5))
    depth=.01*60/86400;lower=wet_area(101.)*depth;upper=wet_area(101.+depth)*depth
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:cfg=tomllib.load(stream)['island']
    flat=flat_config(cfg);flat['num']['local.water_scc_linear']=float(blocks)
    weather=dict(rain_mm=[10.],temp_c=[20.],reference_temp_c=[20.]*336,climate_rain_mm=1000.,reference_height_m=100.,lapse_c_km=0.,day_seconds=86400.,evaluation_start_day=0,seep_m_day=[0.]*6,initial_level_z=101.,duration_seconds=60.,moment_day=0,moment_seconds=60.)
    result=mesh.water(weather,_core.make_config(flat),[],max_step_seconds=60.)
    assert result['simulated_seconds']==60 and result['moment_day']==0 and result['moment_seconds']==60
    assert not result['complete_forcing_interval']
    assert lower-1e-6<=result['input']<=upper+1e-6 and result['outlet']<1e-6
    assert abs(result['residual'])<1e-6 and result['generated_runoff_m3']==0


def loose_config():
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['surface'].update(window_yr=1.,dt_yr=1.,k_ref=0.,creep_d_m2_yr=0.,soil_p0_m_yr=0.,lime_c_kg_m3=0.,slide_return_yr=0.)
    flat=flat_config(c);flat['num']['local.loose_repose']=1.
    return _core.make_config(flat)


def test_loose_gravity_motion_preserves_rock_and_internal_solid_stock():
    m=fixture(4);s=m.state();s['nodes'][:,2]=100.;s['nodes'][:,3]=0.;at=np.argmin(np.sum((s['nodes'][:,:2]-350.)**2,axis=1));s['nodes'][at,3]=100.;m=_core.local_mesh_restore(s);before=m.state()['nodes'];initial=float(np.dot(before[:,6],before[:,3])*.6)
    ledger=m.evolve(loose_config(),42);after=m.state()['nodes'];final=float(np.dot(after[:,6],after[:,3])*.6)
    assert np.array_equal(before[:,2],after[:,2]) and np.all(after[:,3]>=0)
    assert ledger['loose_transfers']>0 and ledger['gravity_out']==0
    assert final==pytest.approx(initial,abs=1e-6)
    assert np.max(after[:,3])<100 and ledger['max_loose_slope_excess_m']<=.00100001
    assert abs(ledger['residual'])<1e-6
    assert ledger['max_loose_transfer_residual_m3']<1e-7


def test_loose_gravity_export_is_counted_once_at_the_fixed_boundary():
    m=fixture(4);s=m.state();s['nodes'][:,2]=100.;s['nodes'][:,3]=np.where(s['nodes'][:,12]>0,0.,100.);m=_core.local_mesh_restore(s);before=m.state()['nodes'];initial=float(np.dot(before[:,6],before[:,3])*.6)
    ledger=m.evolve(loose_config(),42);after=m.state()['nodes'];final=float(np.dot(after[:,6],after[:,3])*.6)
    assert ledger['gravity_out']>0 and ledger['bed_out']==ledger['gravity_out']
    assert np.array_equal(before[before[:,12]>0,2:4],after[after[:,12]>0,2:4])
    assert final+ledger['gravity_out']==pytest.approx(initial,abs=1e-5)
    assert abs(ledger['residual'])<1e-5 and ledger['max_loose_slope_excess_m']<=.00100001
    assert ledger['max_loose_transfer_residual_m3']<1e-7


def test_loose_gravity_does_not_cut_an_unsupported_bare_rock_cliff():
    m=fixture(4);s=m.state();s['nodes'][:,2]=100.+1.3*s['nodes'][:,0];s['nodes'][:,3]=0.;m=_core.local_mesh_restore(s);before=m.state()['nodes'];ledger=m.evolve(loose_config(),42);after=m.state()['nodes']
    assert np.array_equal(before[:,2:4],after[:,2:4])
    assert ledger['loose_transfers']==0 and ledger['gravity_out']==0


def test_loose_gravity_keeps_subnormal_stock_within_arithmetic_resolution():
    m=fixture(2);s=m.state();s['nodes'][:,2]=100.+1.3*s['nodes'][:,0]+.2*s['nodes'][:,1];s['nodes'][:,3]=np.where(s['nodes'][:,12]>0,0.,(np.arange(len(s['nodes']))%7+1)*2e-320);m=_core.local_mesh_restore(s);before=m.state()['nodes'];initial=float(np.dot(before[:,6],before[:,3])*.6)
    assert initial>0
    ledger=m.evolve(loose_config(),42);after=m.state()['nodes'];final=float(np.dot(after[:,6],after[:,3])*.6)
    assert np.all(after[:,3]>=0)
    underflow=64*np.nextafter(0.,1.)*float(np.sum(before[:,6]))
    assert abs(final+ledger['gravity_out']-initial)<=underflow


def test_creep_donor_limit_never_leaves_negative_loose_stock():
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['surface'].update(window_yr=500.,dt_yr=500.,k_ref=0.,soil_p0_m_yr=0.,lime_c_kg_m3=0.,slide_return_yr=0.)
    m=fixture(4);s=m.state();s['nodes'][:,2]=100.+1.3*s['nodes'][:,0]+.2*s['nodes'][:,1];s['nodes'][:,3]=np.where(s['nodes'][:,12]>0,0.,.01+.003*np.sin(s['nodes'][:,0]));m=_core.local_mesh_restore(s);before=m.state()['nodes'];initial=float(np.dot(before[:,6],before[:,3])*.6)
    ledger=m.evolve(_core.make_config(flat_config(c)),42);after=m.state()['nodes'];final=float(np.dot(after[:,6],after[:,3])*.6)
    assert np.all(after[:,3]>=0),float(np.min(after[:,3]))
    assert final==pytest.approx(initial,abs=1e-8)


def test_rock_bank_exhaustion_preserves_nonnegative_loose_stock():
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['surface'].update(window_yr=500.,dt_yr=500.,k_ref=0.,creep_d_m2_yr=0.,soil_p0_m_yr=0.,lime_c_kg_m3=0.,slide_return_yr=1.)
    for seed in range(8):
        m=fixture(2);s=m.state();s['nodes'][:,2]=100.+4.*s['nodes'][:,0]+.2*s['nodes'][:,1];s['nodes'][:,3]=np.where(s['nodes'][:,12]>0,0.,.07+.003*np.sin(s['nodes'][:,0]));m=_core.local_mesh_restore(s)
        ledger=m.evolve(_core.make_config(flat_config(c)),seed);after=m.state()['nodes']
        assert ledger['bank_events']>0
        assert np.all(after[:,3]>=0),float(np.min(after[:,3]))
        assert np.all(after[:,2]>=after[:,5])

def forcing(days=8):
    return dict(rain_mm=[15.]*days,temp_c=[10.]*days,reference_temp_c=[10.]*336,
        climate_rain_mm=1000.,reference_height_m=100.,lapse_c_km=6.5,day_seconds=86400.,evaluation_start_day=0,seep_m_day=[0.]*6)


def test_previous_weather_lists_keep_game_dates_and_match_chronological_land_response():
    mesh,cfg=fixture(1),water_config()
    base=forcing(2)
    prior_rain,prior_temp=[40.,15.,0.,28.],[-5.,-3.,8.,10.]
    warm=dict(base,antecedent_rain_mm=prior_rain,antecedent_temp_c=prior_temp)
    full=dict(base,rain_mm=prior_rain+base['rain_mm'],temp_c=prior_temp+base['temp_c'])
    np.testing.assert_array_equal(mesh.forming_daily_factors(warm,cfg),mesh.forming_daily_factors(full,cfg)[len(prior_rain):])
    def at(weather,start):
        return mesh.water(dict(weather,start_day=start,moment_day=start,moment_seconds=27000.,end_at_moment=True),cfg,[])
    carried,witness=at(warm,0),at(full,len(prior_rain))
    assert carried['moment_day']==0 and carried['input']>at(base,0)['input']
    for name in ('moment_stage','moment_volume','moment_flow'):
        np.testing.assert_array_equal(carried[name],witness[name])
    with pytest.raises(ValueError,match='counts differ'):
        mesh.forming_daily_factors(dict(warm,antecedent_temp_c=[]),cfg)


def test_formed_watershed_seeks_with_the_same_surface_and_underground_inventory():
    from skyisle_gen.config import CONFIG_DIR, load_config
    settings = load_config([CONFIG_DIR / 'watershed_group.toml'])['island']
    flat = flat_config(settings)
    flat['num'].update({'hydro.stream_min_km2': 0., 'local.seconds_per_year': 336*86400.})
    flat['vec'].update({'local.forming_flow_factors': [1.], 'local.forming_flow_weights': [1.]})
    cfg = _core.make_config(flat)
    state = fixture(2).state()
    nodes = state['nodes']
    nodes[:, 2] = 200. + .05*nodes[:, 0] + .01*abs(nodes[:, 1]-350.)
    nodes[:, 3] = .8
    nodes[:, 4] = nodes[:, 2] + np.where((nodes[:, 0]>=250.) & (nodes[:, 0]<=450.), 5., 15.)
    state['strat'].update(t_sed=1000., bed_lime=10., bed_marl=10.)
    terrain = _core.local_mesh_restore(state)
    weather = forcing(4)
    start, end = (1, 0.), (2, 27000.)
    origin = (0, 0.)
    empty, first, following, repeat, rewind, reset = terrain.replay_moments(cfg, weather, [origin, start, end, end, start, origin])
    direct, = terrain.replay_moments(cfg, weather, [end])
    assert empty['day'] == 0 and empty['seconds'] == 0 and empty['pipe_count'] > 0
    assert empty['input_m3'] == empty['final_m3'] == 0
    np.testing.assert_array_equal(empty['moment_volume'], 0.)
    assert first['pipe_count'] > 0 and first['final_m3'] > np.sum(first['moment_volume'])
    mapping = terrain.map_passages(cfg, .2, 230 / 3600.)
    mesh = terrain.hydraulic_mesh(mapping['portal_nodes'])
    topology = mesh.view_mesh()
    for pipe, spec in zip(following['finite_pipes'], mapping['pipes'], strict=True):
        for end in ('inlet', 'spring'):
            node = spec[end + '_node']
            assert pipe[end + '_node'] == node and pipe[end] == topology['portal_cells'][node]
        assert pipe['length_m'] == spec['mapped_length_m']
    assert any(p['moment_return_m3s'] > 0 for p in following['finite_pipes'])
    assert following['finite_pipes'] == repeat['finite_pipes']
    assert following['initial_m3'] == pytest.approx(first['final_m3'], abs=1e-8)
    assert following['input_m3'] + first['input_m3'] == pytest.approx(direct['input_m3'], abs=1e-7)
    for name in ('moment_stage', 'moment_volume', 'moment_flow', 'moment_low'):
        np.testing.assert_allclose(following[name], direct[name], atol=1e-8, rtol=1e-12)
        np.testing.assert_array_equal(rewind[name], first[name])
        np.testing.assert_array_equal(repeat[name], following[name])
        np.testing.assert_array_equal(reset[name], empty[name])


def test_region_ledger_is_passive_and_complements_close_the_whole_surface_budget():
    m=fixture(1);s=m.state();s['nodes'][:,9]=0.;m=_core.local_mesh_restore(s);nc=len(s['cell_metrics'])
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['hydro']['stream_min_km2']=0.;cfg=_core.make_config(flat_config(c));w=forcing(1)
    base=m.water(w,cfg,[0],initial_depth=.01,max_step_seconds=21600.)
    first=np.flatnonzero(s['cell_metrics'][:,0]<350);second=np.flatnonzero(s['cell_metrics'][:,0]>=350);audits=[]
    for cells in (first,second,np.arange(nc)):
        r=m.water(dict(w,audit_cells=cells.tolist(),audit_daily=True),cfg,[0],initial_depth=.01,max_step_seconds=21600.);audit=r['region_audit'];audits.append(audit)
        keys=('final','input','evap','seep','surface_in','surface_out','ground_in','ground_out')
        assert audit['daily_cumulative']==[[audit[k] for k in keys]]
        for key in ('stages','stages_low','volumes','total_storage','mean_transfer_m3s','mean_ground_transfer_m3s','input_m3','evap_m3','seep_m3'):assert np.array_equal(r[key],base[key]),key
        for key in ('initial','final','input','evap','seep','outlet','substeps','retries','iterations'):assert r[key]==base[key],key
        assert audit['model_id']==_core.local_water_region_audit_model_id()
        assert abs(audit['residual'])<1e-7 and audit['max_step_residual']<1e-7
        assert audit['final']==pytest.approx(np.sum(np.asarray(r['volumes'][0])[cells]),abs=1e-8)
        selected=np.zeros(nc,dtype=bool);selected[cells]=True;faces=s['faces'];safe=np.maximum(0,faces[:,1]);cross=selected[faces[:,0]]!=((faces[:,1]>=0)&selected[safe]);sign=np.where(selected[faces[cross,0]],1.,-1.);net=np.asarray(r['mean_transfer_m3s'])[cross]*86400*sign;absolute=np.asarray(r['mean_absolute_transfer_m3s'])[cross]*86400
        assert audit['surface_out']==pytest.approx(np.sum((absolute+net)*.5),abs=1e-8)
        assert audit['surface_in']==pytest.approx(np.sum((absolute-net)*.5),abs=1e-8)
    for key in ('initial','final','input','evap','seep'):assert audits[0][key]+audits[1][key]==pytest.approx(audits[2][key],abs=1e-7)
    for key in ('initial','final','input','evap','seep'):assert audits[2][key]==pytest.approx(base[key],abs=1e-7)
    assert audits[2]['surface_out']==pytest.approx(base['outlet'],abs=1e-7)


def test_region_ledger_counts_conduit_exchange_without_surface_shortcuts():
    m,vertices,cell=backed_up_limestone_fixture();s=m.state();s['nodes'][vertices,8]=1000.;m=_core.local_mesh_restore(s);w=forcing(1);w.update(initial_level_z=130.,day_seconds=1.,audit_cells=[cell])
    r=m.water(w,water_config(),[0],max_step_seconds=.25);audit=r['region_audit'];source=np.asarray(r['ground_from']);target=np.asarray(r['ground_to']);flow=np.asarray(r['mean_ground_transfer_m3s']);net=np.sum(flow[source==cell])-np.sum(flow[target==cell])
    assert abs(audit['residual'])<1e-7 and audit['max_step_residual']<1e-7
    assert audit['ground_in']-audit['ground_out']==pytest.approx(-net,abs=1e-8)
    assert audit['ground_in']+audit['ground_out']>0
    assert audit['final']==pytest.approx(r['volumes'][0][cell],abs=1e-8)


def test_closing_a_mapped_return_keeps_its_weather_sources_and_frees_its_surface():
    mesh, _, cell = backed_up_limestone_fixture()
    weather = dict(forcing(1), initial_level_z=130., day_seconds=1., audit_cells=[cell])
    cfg = water_config()
    before = mesh.water(weather, cfg, [0], max_step_seconds=.25)
    spring = int(before['conduit_return'][cell])
    assert spring >= 0
    closed = mesh.water(dict(weather, closed_return_cells=[spring]), cfg, [0], max_step_seconds=.25)
    np.testing.assert_array_equal(before['runoff_inlet'], closed['runoff_inlet'])
    expected = np.where(before['conduit_return'] == spring, -2, before['conduit_return'])
    np.testing.assert_array_equal(closed['conduit_return'], expected)
    assert closed['closed_return_cells'] == [spring]
    assert closed['region_audit']['ground_in'] == closed['region_audit']['ground_out'] == 0
    assert abs(closed['residual']) < 1e-6
    with pytest.raises(ValueError, match='return control'):
        mesh.water(dict(weather, closed_return_cells=[-1]), cfg, [], max_step_seconds=.25)


def test_bounded_passage_stores_water_separately_and_returns_it_to_the_surface():
    mesh = fixture(1)
    state = mesh.state()
    nodes = state['nodes']
    nodes[:, 2] = 100. + .02 * nodes[:, 0]
    nodes[:, 3] = 0.
    limestone = (nodes[:, 0] >= 250) & (nodes[:, 0] <= 550)
    nodes[:, 4] = nodes[:, 2] + np.where(limestone, 5., 15.)
    state['strat'].update(t_sed=1000., bed_lime=10., bed_marl=10.)
    mesh = _core.local_mesh_restore(state)
    weather = dict(forcing(2), moment_day=1, moment_seconds=86400.)
    cfg = water_config()
    ideal = mesh.water(dict(weather, duration_seconds=1., moment_day=0, moment_seconds=1.),
                       cfg, [], max_step_seconds=1.)
    returns = np.asarray(ideal['conduit_return'])
    bottom = mesh.dry_levels()
    candidates = np.flatnonzero((returns >= 0) & (bottom > bottom[np.maximum(0, returns)]))
    inlet = int(candidates[np.argmax(bottom[candidates]-bottom[returns[candidates]])])
    spring = int(returns[inlet])
    spec = dict(inlet=inlet, spring=spring, side_m=1., manning_n=.035)
    result = mesh.water(dict(weather, finite_pipes=[spec], audit_cells=[inlet]),
                        cfg, [0, 1], max_step_seconds=3600.)
    pipe, = result['finite_pipes']
    assert result['initial'] == pipe['initial_m3'] == 0
    assert pipe['return_m3'] > 0 and 0 < pipe['final_m3'] <= pipe['capacity_m3']+1e-8
    assert pipe['intake_m3'] == pytest.approx(pipe['return_m3']+pipe['final_m3'],abs=1e-6)
    assert pipe['intake_m3'] == pytest.approx(result['region_audit']['ground_out']-result['region_audit']['ground_in'],abs=1e-6)
    assert abs(result['region_audit']['residual']) < 1e-6 and abs(result['residual']) < 1e-6
    assert pipe['moment_m3'] == pipe['day_end_m3'][-1] == pipe['final_m3']
    for volumes, total, buried in zip(result['volumes'], result['total_storage'], pipe['day_end_m3']):
        assert len(volumes) == len(bottom)
        assert sum(volumes) + buried == pytest.approx(total,abs=1e-6)
    continuation = dict(weather, start_day=1, initial_volumes=np.array(result['volumes'][0]),
                        finite_pipes=[dict(spec,initial_m3=pipe['day_end_m3'][0])])
    resumed = mesh.water(continuation,cfg,[1],max_step_seconds=3600.)
    assert resumed['initial'] == pytest.approx(result['total_storage'][0],abs=1e-6)
    assert abs(resumed['residual']) < 1e-6


def test_forming_floods_overtop_a_finite_contact_and_conserve_source_water():
    mesh = fixture(2)
    state = mesh.state()
    nodes = state['nodes']
    nodes[:, 2] = 100. + .04*nodes[:, 0] + .01*abs(nodes[:, 1]-350.)
    nodes[:, 3] = 0.
    band = (nodes[:, 0] >= 250) & (nodes[:, 0] <= 450)
    nodes[:, 4] = nodes[:, 2] + np.where(band, 5., 15.)
    state['strat'].update(t_sed=1000., bed_lime=10., bed_marl=10.)
    mesh = _core.local_mesh_restore(state)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:
        c = tomllib.load(stream)['island']
    flat = flat_config(c)
    flat['num'].update({'hydro.stream_min_km2':0.,'local.passage_side_m':.15,
                        'local.passage_manning_n':.035,'local.seconds_per_year':336*86400.})
    flat['vec'].update({'local.forming_flow_factors':[.1,6.],'local.forming_flow_weights':[.8,.2]})
    result = mesh.passage_routing(_core.make_config(flat))
    assert result['contacts'] > 0 and result['max_budget_difference_m3yr'] < 1e-7
    assert result['input_m3yr'] == pytest.approx(result['exit_m3yr'],abs=1e-7)
    assert np.any(result['captured_m3yr']>0)
    flat['num']['local.passage_side_m'] = 0.
    bypass = mesh.passage_routing(_core.make_config(flat))
    assert not np.any(bypass['captured_m3yr'])
    assert result['input_m3yr'] == bypass['input_m3yr']
    # Identical mean input in a single regime need not deliver the same
    # surface-forming power when a finite passage spills during rare floods.
    flat['num']['local.passage_side_m'] = .15
    flat['vec'].update({'local.forming_flow_factors':[1.28],'local.forming_flow_weights':[1.]})
    mean = mesh.passage_routing(_core.make_config(flat))
    assert np.max(np.abs(result['area_power']-mean['area_power'])) > .01


def test_forming_weather_preserves_the_mean_after_spinup():
    mesh = fixture(2)
    weather = forcing(336)
    weather['rain_mm'] = np.linspace(0., 32., 336).tolist()
    cfg = config()
    spinup = 44
    expected = mesh.forming_daily_factors(weather, cfg)[spinup:]

    formed = mesh.forming_weather(weather, cfg, spinup)
    assert formed['seconds_per_year'] == len(weather['reference_temp_c']) * weather['day_seconds']
    assert sum(formed['weights']) == pytest.approx(1.)
    assert np.dot(formed['factors'], formed['weights']) == pytest.approx(expected.mean())
    assert formed['factors'] == sorted(formed['factors'])

    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:
        flat=flat_config(tomllib.load(stream)['island'])
    flat['num']['watershed.lake_banks']=1.
    shore=_core.make_config(flat)
    with pytest.raises(ValueError,match='daily wind'):
        mesh.forming_weather(weather,shore,spinup)
    weather['wind_ms']=np.linspace(0.,12.,336).tolist()
    weather['wind_from_deg']=(np.arange(336)*13%360).tolist()
    observed=mesh.forming_weather(weather,shore,spinup)
    for field in ('wind_ms','wind_from_deg','temp_c'):
        assert observed[field]==weather[field][spinup:]


def test_lake_supply_removes_shore_runoff_and_intercepts_each_external_parcel_once():
    mesh=fixture(1);s=mesh.state();r=mesh.routing()['receiver'];mouths=np.flatnonzero(r<0)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    flat=flat_config(c);flat['num'].update({'local.passage_side_m':0.,'local.passage_manning_n':.035,'local.seconds_per_year':336*86400.})
    flat['vec'].update({'local.forming_flow_factors':[1.],'local.forming_flow_weights':[1.]});cfg=_core.make_config(flat);w=forcing(9)
    ref=mesh.fast_supply(w,cfg,mouths.tolist());foot=s['nodes'][:,6]*.2
    trial=mesh.lake_supply(w,cfg,mouths.tolist(),foot.tolist())
    assert sum(trial['land_runoff_m3'])==pytest.approx(ref['input_m3']*.2,rel=1e-11)
    assert trial['exit_m3']==0. and sum(trial['lake_in_m3'])==pytest.approx(ref['input_m3']*.8,rel=1e-11)
    assert trial['max_day_residual_m3']<1e-7


def test_facet_routing_recovers_an_oblique_plane_and_closes_water_and_sediment():
    raw=fixture(2,levels=np.full((6,6),2,np.uint8)).state();n=raw['nodes'];n[:,2]=300.-.02*n[:,0]-.008*n[:,1];n[:,3]=.5
    n[:,4]=n[:,2]+np.where((n[:,0]>=300.)&(n[:,0]<=450.),5.,15.);raw['strat'].update(t_sed=1000.,bed_lime=10.,bed_marl=10.)
    mesh=_core.local_mesh_restore(raw);r=mesh.facet_routing();k=np.flatnonzero((n[:,0]>200.)&(n[:,0]<500.)&(n[:,1]>200.)&(n[:,1]<500.));j=r['receiver'][k];l=r['secondary'][k];w=r['secondary_fraction'][k]
    assert np.all(l>=0) and np.all((w>0)&(w<=.5));vec=(1.-w[:,None])*(n[j,:2]-n[k,:2])+w[:,None]*(n[l,:2]-n[k,:2]);np.testing.assert_allclose(vec[:,1]/vec[:,0],.4,atol=1e-11)
    assert r['annual_water_m3'][r['receiver']<0].sum()==pytest.approx(np.dot(n[:,6],n[:,7])*.001)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    flat=flat_config(c);flat['num'].update({'surface.karst':1.,'surface.window_yr':300.,'surface.dt_yr':50.,'local.facet_flow':1.,
        'hydro.stream_min_km2':.001,'local.passage_side_m':1.21,'local.passage_manning_n':.035,'local.seconds_per_year':336*86400.,'local.record_final_bedload':1.})
    flat['vec'].update({'local.forming_flow_factors':[.01,1.99],'local.forming_flow_weights':[.5,.5]});cfg=_core.make_config(flat)
    hydro=mesh.passage_routing(cfg);assert hydro['input_m3yr']==pytest.approx(hydro['exit_m3yr'],rel=1e-12)
    led=mesh.evolve(cfg,42);assert abs(led['residual'])<1e-5 and led['years']==300.;assert len(led['final_sediment_secondary_fraction'])==len(n)


def test_mapped_source_passages_reach_hydraulics_without_using_the_legacy_sink_map():
    solid = fixture(2)
    state = solid.state()
    n = state['nodes']
    n[:,2] = 200. + .05*n[:,0] + .01*abs(n[:,1]-350.)
    n[:,3] = 0.
    n[:,4] = n[:,2] + np.where((n[:,0]>=250.)&(n[:,0]<=450.),5.,15.)
    state['strat'].update(t_sed=1000.,bed_lime=10.,bed_marl=10.)
    solid = _core.local_mesh_restore(state)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:
        c=tomllib.load(stream)['island']
    flat=flat_config(c)
    flat['num'].update({'local.passage_side_m':.5,'local.passage_manning_n':.035,
                        'local.seconds_per_year':336*86400.,'hydro.stream_min_km2':0.})
    flat['vec'].update({'local.forming_flow_factors':[1.],'local.forming_flow_weights':[1.]})
    cfg=_core.make_config(flat);r=solid.passage_routing(cfg)
    ins=np.flatnonzero(r['destination']>=0)
    mapped = solid.map_passages(cfg, .2, 230 / 3600.)
    specs = mapped['pipes']
    unbinned = flat_config(c)
    unbinned['num'].update({'local.passage_side_m':.5, 'local.passage_manning_n':.035, 'hydro.stream_min_km2':0.})
    assert solid.map_passages(_core.make_config(unbinned), .2, 230 / 3600.) == mapped
    assert [pipe['inlet_node'] for pipe in specs] == ins.tolist()
    for pipe in specs:
        k = pipe['inlet_node']
        assert pipe['spring_node'] == r['destination'][k]
        assert pipe['mapped_length_m'] == r['length_m'][k]
    assert len(specs)>1
    water=solid.hydraulic_mesh(mapped['portal_nodes'])
    result=water.water(dict(forcing(1),source_passages=True,finite_pipes=specs),cfg,[0],max_step_seconds=3600.)
    assert np.all(result['conduit_return']==-2)
    assert len(result['finite_pipes'])==len(specs)
    for p in result['finite_pipes']:
        assert p['intake_m3'] == pytest.approx(p['return_m3']+p['final_m3'],abs=1e-6)
    assert abs(result['residual']) < 1e-6 and result['max_surface_balance_error'] < 1e-6


def test_refined_watershed_keeps_native_spring_endpoints_and_pore_capacity():
    source_state = fixture(1).state()
    source_state['hydraulic'] = False
    nodes = source_state['nodes']
    nodes[:, 2] = 200. + .05 * nodes[:, 0] + .01 * abs(nodes[:, 1] - 350.)
    nodes[:, 3] = .3 + nodes[:, 1] * .0005
    nodes[:, 4] = nodes[:, 2] + np.where((nodes[:, 0] >= 250.) & (nodes[:, 0] <= 450.), 5., 15.)
    source_state['strat'].update(t_sed=1000., bed_lime=10., bed_marl=10.)
    source = _core.local_mesh_restore(source_state)
    target_state = fixture(4, levels=np.full((6, 6), 4, np.uint8)).state()
    target_state['hydraulic'] = False
    target = _core.local_mesh_restore(target_state)
    with (Path(__file__).resolve().parents[1] / 'config/default.toml').open('rb') as stream:
        cfg = flat_config(tomllib.load(stream)['island'])
    cfg['num'].update({'local.passage_side_m': .5, 'local.passage_manning_n': .035,
                       'local.seconds_per_year': 336 * 86400., 'hydro.stream_min_km2': 0.,
                       'local.covered_flux_m_s': 6.5e-6})
    cfg['vec'].update({'local.forming_flow_factors': [1.], 'local.forming_flow_weights': [1.]})
    cfg = _core.make_config(cfg)
    original = source.map_passages(cfg, .2, 230 / 3600.)
    fine = target.project_watershed(source, cfg, .2, 230 / 3600.)
    np.testing.assert_array_equal(target.state()['nodes'], target_state['nodes'])
    assert len(original['pipes']) == len(fine['pipes'])
    assert any(pipe.get('covered_nodes') for pipe in fine['pipes'])
    refined = fine['terrain'].state()['nodes']
    for before, after in zip(original['pipes'], fine['pipes']):
        for endpoint in ('inlet_node', 'spring_node'):
            np.testing.assert_array_equal(nodes[before[endpoint], :2], refined[after[endpoint], :2])
        old_ids = before['covered_nodes']
        new_ids = after['covered_nodes']
        new_areas = refined[new_ids, 6]
        assert np.dot(new_areas, after['covered_weights']) == pytest.approx(nodes[old_ids, 6].sum(), rel=1e-11)
        assert np.dot(new_areas, after['covered_soil_per_area']) == pytest.approx(np.dot(nodes[old_ids, 6], nodes[old_ids, 3]), rel=1e-11)


def test_rock_slope_runout_transfers_actual_scar_material_beyond_a_fine_face():
    rr,cc=np.indices((7,7))
    height=100.+np.where(cc>=4,280.,np.where(cc==3,70.,0.))+.05*(rr-3)**2
    mesh=fixture(4,height)
    state=mesh.state();state['nodes'][:,3]=0.;state['nodes'][:,5]=0.;mesh=_core.local_mesh_restore(state)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:
        c=tomllib.load(stream)['island']
    c['surface'].update(karst=False,window_yr=100.,dt_yr=25.,slide_return_yr=5.,
                        k_ref=0.,creep_d_m2_yr=0.,soil_p0_m_yr=0.,lime_c_kg_m3=0.)
    flat=flat_config(c);flat['num'].update({'local.slope_runout':1.,'local.source_group':42.,'local.record_runout':1.})
    r=mesh.evolve(_core.make_config(flat),42)
    assert r['bank_events']>0 and r['max_slide_travel_m']>25.
    assert abs(r['residual'])<1e-4 and r['max_slide_mass_error_m3']<1e-5
    e=r['slide_events']
    np.testing.assert_allclose(e[:,7]+e[:,8],e[:,9]+e[:,10],rtol=1e-10,atol=1e-5)


def test_mobile_bed_uses_finite_loose_material_and_signed_fluxes():
    mesh=fixture(1);s=mesh.state();nodes=s['nodes'];nodes[:,2:4]=[100.,.05]
    mesh=_core.local_mesh_restore(s)
    cells=s['cell_metrics'];faces=s['faces']
    interior=(faces[:,1]>=0)
    ids=np.flatnonzero(interior & (cells[faces[:,0],0]>200)&(cells[faces[:,0],0]<490))
    fi=int(ids[len(ids)//2]);flux=np.zeros(len(faces));flux[fi]=250.
    floor=nodes[:,3]*.4
    observation=dict(stage=np.full(len(cells),101.),volume=cells[:,2]*.95,face_flow=flux,immobile_soil_m=floor)
    r=mesh.mobile_bed_step(observation,60.,.03,.035,1.,.1)
    after=mesh.state()['nodes']
    assert r['bed_loss_m3']>0 and r['bed_gain_m3']>0 and abs(r['residual_m3'])<1e-8
    assert (after[:,3]>=floor-1e-10).all() and np.array_equal(nodes[:,2],after[:,2])
    assert abs(np.dot(after[:,3]-nodes[:,3],nodes[:,6])) < 1e-8
    flat=_core.local_mesh_restore(s).mobile_bed_step(dict(observation,face_flow=np.zeros_like(flux)),60.,.03,.035,1.,.1)
    assert flat['bed_loss_m3']==flat['bed_gain_m3']==0 and flat['seconds']==60.


def test_mobile_shape_event_conserves_both_inventories_and_stops_at_the_requested_time():
    rows=[]
    for k in range(9):
        z=100.-.15*k
        bed=np.array([z+3,z+.1,z,z+.1,z+3])
        rows.append(dict(station=15.*k,flow=4.,x=[-6.,-2.,0.,2.,6.],bed=bed.tolist(),immobile_z=(bed-.6).tolist()))
    settings=dict(grain_m=.01,porosity=.4,skin_fraction=1.,sediment_in_m3s=0.,geometry_tolerance_m=.005)
    r=_core.channel_mobile_event(rows,.035,[.5]*len(rows),120.,99.35,settings)
    assert r['status']=='interval_complete' and r['elapsed_seconds']==120.
    assert abs(r['residual_m3'])<1e-6 and abs(r['sediment_residual_m3'])<1e-7
    assert r['sediment_out_m3']>0 and r['bed_change_m3']<0
    assert np.all(np.asarray(r['bed'])>=np.array([row['immobile_z'] for row in rows])-1e-10)
    for row,bed in zip(rows,r['bed']):row['bed']=bed
    same=_core.channel_mobile_event(rows,.035,r['depth'],30.,99.35,
        dict(settings,initial_area=r['area_m2'],initial_flow=r['discharge'],skin_fraction=0.))
    assert same['status']=='interval_complete' and same['bed_change_m3']==0.
    fed=_core.channel_mobile_event(rows,.035,r['depth'],30.,99.35,dict(settings,initial_area=r['area_m2'],
        initial_flow=r['discharge'],inlet_capacity_fraction=1.,inlet_stock_m3=.0002,inlet_recharge_m3s=.00001))
    assert fed['sediment_in_m3']>0 and fed['final_inlet_stock_m3']>=0
    assert fed['final_inlet_stock_m3']+fed['sediment_in_m3']==pytest.approx(.0002+30*.00001,abs=1e-12)


def test_mobile_channel_starts_dry_and_accepts_observed_rising_inflow():
    rows=[dict(station=10.*k,x=[-2.,0.,2.],bed=[2.,0.,2.],immobile_z=[2.,0.,2.],flow=0.) for k in range(5)]
    ctl=dict(grain_m=.03,porosity=.3,skin_fraction=.5,sediment_in_m3s=0.,geometry_tolerance_m=.001)
    dry=_core.channel_mobile_event(rows,.035,[0.]*5,40.,0.,ctl)
    assert dry['status']=='interval_complete' and sum(dry['area_m2'])==0
    for row in rows:row['flow']=.02
    wet=_core.channel_mobile_event(rows,.035,dry['depth'],60.,0.,dict(ctl,inlet_stage_z=.3,initial_area=dry['area_m2'],initial_flow=dry['discharge']))
    assert wet['status']=='interval_complete' and wet['area_m2'][0]>0 and abs(wet['residual_m3'])<1e-9


def test_covered_streambed_charges_finite_pores_then_returns_only_stored_water():
    mesh=fixture(1);state=mesh.state();n=state['nodes']
    n[:,2]=110.+.025*n[:,0];n[:,3]=.8
    n[:,4]=n[:,2]+np.where((n[:,0]>=250.)&(n[:,0]<=550.),5.,15.)
    state['strat'].update(t_sed=1000.,bed_lime=10.,bed_marl=10.)
    mesh=_core.local_mesh_restore(state);cfg=water_config()
    w=dict(forcing(3),moment_day=2,moment_seconds=86400.)
    baseline=mesh.water(dict(w,duration_seconds=1.,moment_day=0,moment_seconds=1.),cfg,[],max_step_seconds=1.)
    target=baseline['conduit_return'];bottom=mesh.dry_levels()
    options=np.flatnonzero((target>=0)&(bottom>bottom[np.maximum(target,0)]))
    inlet=int(options[np.argmax(bottom[options]-bottom[target[options]])])
    spring=int(target[inlet]);members=np.flatnonzero(target==spring).tolist()
    spec=dict(inlet=inlet,spring=spring,side_m=1.,manning_n=.035,
              covered_flux_m_s=6.5e-6,specific_yield=.2,ground_speed_m_s=.1)
    result=mesh.water(dict(w,finite_pipes=[spec],audit_cells=members),cfg,[0,1,2],max_step_seconds=1800.)
    store,=result['finite_pipes']
    assert store['covered'] and store['initial_m3']==0 and store['return_m3']>0
    assert store['capacity_m3']==pytest.approx(.2*store['recharge_area_m2']*.8)
    assert 0 < store['final_m3'] <= store['capacity_m3']
    assert store['intake_m3'] == pytest.approx(store['return_m3']+store['final_m3'],abs=1e-6)
    assert np.sum(result['volumes'][-1])+store['final_m3']==pytest.approx(result['final'],abs=1e-6)
    assert abs(result['residual'])<1e-6 and abs(result['region_audit']['residual'])<1e-6
    assert store['intake_m3']==pytest.approx(result['region_audit']['ground_out'],abs=1e-6)
    capacity=store['patch_capacity_m3'];assert sum(capacity)==pytest.approx(store['capacity_m3'],rel=5e-15)
    full=dict(spec,initial_m3=sum(capacity),initial_patch_m3=capacity)
    saturated=mesh.water(dict(w,finite_pipes=[full],start_day=2,duration_seconds=10.,initial_volumes=result['moment_volume'],moment_day=2,moment_seconds=10.),cfg,[],max_step_seconds=10.)
    assert saturated['finite_pipes'][0]['initial_m3']==pytest.approx(sum(capacity),rel=5e-15)
    excess=capacity.copy();excess[0]=np.nextafter(excess[0],np.inf)
    with pytest.raises(ValueError,match='invalid patch inventory'):
        mesh.water(dict(w,finite_pipes=[dict(full,initial_patch_m3=excess)],start_day=2,duration_seconds=10.,initial_volumes=result['moment_volume']),cfg,[],max_step_seconds=10.)


def test_fractional_day_restart_preserves_cumulative_time_and_water():
    mesh=fixture(1);cfg=water_config();w=dict(forcing(1),moment_day=0,resolve_surface=True)
    first=mesh.water(dict(w,moment_seconds=900.,duration_seconds=900.),cfg,[],max_step_seconds=300.)
    second=mesh.water(dict(w,start_seconds=900.,moment_seconds=1800.,duration_seconds=900.,
                          initial_volumes=first['moment_volume']),cfg,[],max_step_seconds=300.)
    assert first['simulated_seconds']==second['simulated_seconds']==900.
    assert second['initial']==pytest.approx(first['final'],abs=1e-8)
    assert second['moment_seconds']==1800. and abs(second['residual'])<1e-6
    with pytest.raises(ValueError,match='fractional restart'):
        mesh.water(dict(w,start_seconds=900.,moment_seconds=1200.,duration_seconds=300.),cfg,[],max_step_seconds=300.)


def test_bounded_replay_returns_midnight_without_applying_next_day_rain():
    mesh = fixture(1)
    cfg = water_config()
    weather = dict(forcing(2), rain_mm=[10., 100.])
    midnight = mesh.water(dict(weather, moment_day=1, moment_seconds=0., duration_seconds=86400.),
                         cfg, [], max_step_seconds=10800.)
    end_of_day = mesh.water(dict(weather, moment_day=0, moment_seconds=86400., duration_seconds=86400.),
                           cfg, [], max_step_seconds=10800.)
    assert midnight['moment_day'] == 1 and midnight['moment_seconds'] == 0.
    assert midnight['simulated_seconds'] == 86400. and midnight['input'] == end_of_day['input']
    for key in ('moment_stage', 'moment_low', 'moment_volume', 'moment_flow'):
        np.testing.assert_array_equal(midnight[key], end_of_day[key])


def test_overlapping_reach_samples_use_one_finite_native_inventory():
    rows=[];ids=[];weights=[];rock=[];soil=[];area=[]
    for k in range(8):
        level=105.-.18*k
        # The middle three samples share one physical bed control. Its area
        # is deliberately smaller than their combined nominal strip area.
        indices=[3*k,3*k+1,3*k+1,3*k+1,3*k+2]
        rock.extend([level+1.8,level-.1,level+1.8]);soil.extend([.2,.1,.2]);area.extend([20.,12.,20.])
        y=[rock[i]+soil[i] for i in indices]
        rows.append(dict(station=10.*k,flow=4.,x=[-5.,-2.,0.,2.,5.],bed=y,immobile_z=[rock[i] for i in indices]))
        ids.append([[i,i,i] for i in indices]);weights.append([[1.,0.,0.] for _ in indices])
    params=dict(grain_m=.01,porosity=.4,skin_fraction=1.,sediment_in_m3s=0.,geometry_tolerance_m=.002,
        terrain_vertices=ids,terrain_barycentric=weights,terrain_rock=rock,terrain_soil=soil,
        terrain_immobile_soil=[0.]*len(soil),terrain_area=area)
    r=_core.channel_mobile_event(rows,.035,[.5]*len(rows),90.,104.3,params)
    assert r['status']=='interval_complete' and r['owned_terrain_area_m2']<r['nominal_strip_area_m2']
    after=np.asarray(r['terrain_soil']);mass=float(np.dot(after-soil,area)*.6)
    assert min(after)>=0 and r['sediment_out_m3']>0
    assert abs(mass+r['sediment_out_m3']-r['sediment_in_m3'])<1e-8 and abs(r['residual_m3'])<1e-6
    for row,bary in zip(r['bed'],ids):np.testing.assert_allclose(row,[rock[i[0]]+after[i[0]] for i in bary],atol=1e-10)


@pytest.mark.parametrize('cells',[[0,0],[-1],[1000000]])
def test_region_ledger_rejects_duplicate_or_nonphysical_cells(cells):
    with pytest.raises(ValueError,match='audit'):
        fixture(1).water(dict(forcing(1),audit_cells=cells),water_config(),[],max_step_seconds=21600.)


def test_transverse_bedload_reverses_with_curvature_and_conserves_real_material():
    rows=[];rock=[];soil=[];vertices=[];weights=[]
    for k in range(6):
        y=np.array([1.8,.1,0.,.1,1.8])+100.-.24*k;rock.extend(y-1.);soil.extend([1.]*5)
        rows.append(dict(station=10.*k,flow=5.,x=[-4.,-1.,0.,1.,4.],bed=y.tolist(),immobile_z=(y-1.).tolist()))
        vertices.append([[5*k+j]*3 for j in range(5)]);weights.append([[1.,0.,0.]]*5)
    base=dict(grain_m=.006,porosity=.3,skin_fraction=1.,geometry_tolerance_m=.001,sediment_in_m3s=0.,terrain_area=[20.]*30,
              terrain_rock=rock,terrain_soil=soil,terrain_immobile_soil=[0.]*30,terrain_vertices=vertices,terrain_barycentric=weights,
              secondary_strength=7.,transverse_gravity=1.5)
    runs=[_core.channel_mobile_event(rows,.035,[.7]*6,90.,99.45,dict(base,curvature_per_m=[c]*6)) for c in (-.02,.02)]
    for r in runs:
        assert r['status']=='interval_complete' and r['internal_transverse_solid_m3']>0
        change=.7*20.*np.sum(np.array(r['terrain_soil'])-soil)
        assert abs(change+r['sediment_out_m3'])<1e-7 and np.min(r['terrain_soil'])>=0
    left,right=(np.array(r['terrain_soil']).reshape(6,5) for r in runs)
    np.testing.assert_allclose(left,right[:,::-1],atol=1e-8)
    assert np.max(abs(left-right))>1e-5


@pytest.mark.parametrize('conduit',[False,True])
def test_exact_evaluation_cache_preserves_all_physical_results(conduit):
    if conduit:
        m,vertices,_=backed_up_limestone_fixture();state=m.state();state['nodes'][vertices,8]=1000.;m=_core.local_mesh_restore(state)
    else:m=fixture(2)
    w=forcing(1);w.update(duration_seconds=3600.,moment_day=0,moment_seconds=3600.,audit_cells=[0],initial_level_z=130. if conduit else 103.)
    if not conduit:w['rain_mm']=[0.]
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    flat=flat_config(c);results=[]
    for cached in (False,True):
        flat['num']['local.water_exact_evaluation_cache']=float(cached);results.append(m.water(w,_core.make_config(flat),[],max_step_seconds=1800.))
    assert results[1]['cached_storage_checks']>0
    if not conduit:assert results[1]['cached_satisfied_smoother_rows']>0
    ignored={'evaluation_cache','cached_storage_checks','cached_satisfied_smoother_rows','cached_dry_member_queries','setup_seconds','smoothing_seconds','linear_seconds','line_search_seconds'}
    for key in results[0]:
        if key in ignored:continue
        a,b=results[0][key],results[1][key]
        if isinstance(a,np.ndarray):assert np.array_equal(a,b),key
        else:assert a==b,key


def test_dry_composite_blocks_preserve_stock_and_roundoff_summation():
    m=fixture(4);state=m.state();n=state['nodes'];x=n[:,0];z=n[:,1];n[:,2]=100.+.001*((x-350.)**2+(z-350.)**2);n[n[:,12]>0,2]=310.;n[:,3]=0;n[:,4]=n[:,2]+5.;n[:,7:10]=0
    notch=(abs(x-350.)<26)&(z<=75.);n[notch,2]=110.;n[notch,4]=n[notch,2]+15.;state['strat'].update(t_cap=0.,t_sed=1000.,t_gab=1000.,bed_lime=10.,bed_marl=10.,bed_phase=0.);m=_core.local_mesh_restore(state).hydraulic_mesh();w=forcing(1);w.update(initial_level_z=105.,rain_mm=[0.],duration_seconds=60.,moment_day=0,moment_seconds=60.)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    flat=flat_config(c);flat['num']['local.water_threads']=4.;results=[]
    for cached in (False,True):
        flat['num']['local.water_exact_evaluation_cache']=float(cached);results.append(m.water(w,_core.make_config(flat),[],max_step_seconds=60.))
    assert results[1]['cached_dry_member_queries']>0
    for key in ('moment_stage','moment_low','moment_volume','moment_flow','mean_transfer_m3s','mean_ground_transfer_m3s'):
        assert np.array_equal(np.asarray(results[0][key]).view(np.uint8),np.asarray(results[1][key]).view(np.uint8)),key
    for key in ('initial','final','input','evap','seep','outlet','residual','substeps','iterations','retries'):assert results[0][key]==results[1][key],key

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


def test_parallel_evaluator_preserves_serial_physical_results_bitwise():
    m=fixture(4);w=forcing(3)
    assert len(m.state()['cell_metrics'])>=64
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    flat=flat_config(c);flat['num']['local.water_threads']=1.;serial=m.water(w,_core.make_config(flat),[0,2],max_step_seconds=10800.)
    flat['num']['local.water_threads']=4.;parallel=m.water(w,_core.make_config(flat),[0,2],max_step_seconds=10800.)
    for key in ('initial','final','input','outlet','evap','seep','residual','iterations','substeps','retries','spring_mode_changes'):assert parallel[key]==serial[key]
    for key in ('total_storage','mean_transfer_m3s','minimum_volume','minimum_stage','minimum_low','volumes','stages','stages_low'):assert np.array_equal(parallel[key],serial[key])


def test_future_weather_does_not_change_an_already_simulated_water_snapshot():
    mesh=fixture(4);short=forcing(3);long=forcing(6);long['rain_mm'][3:]=[150.,0.,300.]
    short.update(moment_day=2,moment_seconds=27000.);long.update(moment_day=2,moment_seconds=27000.)
    a=mesh.water(short,water_config(),[2],max_step_seconds=10800.);b=mesh.water(long,water_config(),[2],max_step_seconds=10800.)
    assert np.array_equal(a['total_storage'],b['total_storage'][:3])
    for key in ('volumes','stages','stages_low','moment_stage','moment_low','moment_volume','moment_flow'):assert np.array_equal(a[key],b[key])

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


def test_empty_composite_storage_uses_each_cells_dry_bed():
    assert _core.local_water_empty_storage_probe() == [0., 0., 0.]


def test_restart_preserves_inventory_and_forcing_history():
    m=fixture(1);w=forcing(6)
    saved={}
    def frame(day,stage,volume,active,step,low=None,seconds=None):
        if day==2:saved.update(active=active.tolist(),step=step)
    full=m.water(w,water_config(),[2,5],max_step_seconds=21600.,day_frame=frame)
    w['start_day']=3;w['initial_volumes']=np.array(full['volumes'][0])
    w['initial_active']=saved['active'];w['initial_step_seconds']=saved['step']
    if 'stages_low' in full:w.update(initial_head_hi=np.array(full['stages'][0]),initial_head_lo=np.array(full['stages_low'][0]))
    restart=m.water(w,water_config(),[5],max_step_seconds=21600.)
    assert restart['initial']==pytest.approx(full['total_storage'][2],abs=1e-6)
    assert restart['final']==pytest.approx(full['final'],rel=1e-7,abs=1e-6)
    assert abs(restart['residual'])<1e-5


def test_almost_level_lake_does_not_lose_the_best_representable_root():
    m=fixture(2);s=m.state();x=s['nodes'][:,0];z=s['nodes'][:,1]
    s['nodes'][:,2]=10100.+.0008*((x-350.)**2+(z-350.)**2)
    s['nodes'][:,4:6]+=10000.
    s['nodes'][:,3]=0;s['nodes'][:,7:10]=0
    m=_core.local_mesh_restore(s);w=forcing(1);w['rain_mm']=[0.];w['initial_level_z']=10110.
    base=m.water(w,water_config(),[0],max_step_seconds=86400.)
    assert base['initial']>0
    w.pop('initial_level_z');vol=np.array(base['volumes'][0]);w['initial_volumes']=vol*(1+1e-12*np.sin(np.arange(len(vol))))
    r=m.water(w,water_config(),[0],max_step_seconds=86400.)
    assert abs(r['residual'])<1e-6
    assert r['final']==pytest.approx(r['initial'],abs=1e-6)
    # Near the dry contact, inverting a negligible (below 1e-40 m3)
    # volume is ill-conditioned. Check the actual resolved wet surface.
    wet=np.asarray(r['volumes'][0])>1e-6
    assert np.max(np.abs(np.asarray(r['stages'][0])[wet]-np.asarray(base['stages'][0])[wet]))<1e-8
    assert r['retries']==0


def test_preloaded_lake_levels_relax_under_a_large_implicit_step():
    m=fixture(2);s=m.state();x=s['nodes'][:,0];z=s['nodes'][:,1]
    s['nodes'][:,2]=10100.+.0008*((x-350.)**2+(z-350.)**2)
    s['nodes'][:,4:6]+=10000.
    s['nodes'][:,3]=0;s['nodes'][:,7:10]=0
    m=_core.local_mesh_restore(s);w=forcing(1);w.update(rain_mm=[0.],initial_level_z=10110.)
    base=m.water(w,water_config(),[0],max_step_seconds=86400.)
    assert base['initial']>0
    w.pop('initial_level_z');v=np.array(base['volumes'][0]);w['initial_volumes']=v*(1+1e-3*np.sin(np.arange(len(v))))
    r=m.water(w,water_config(),[0],max_step_seconds=86400.)
    assert abs(r['residual'])<1e-6
    assert r['final']==pytest.approx(r['initial'],abs=1e-6)
    wet=np.asarray(r['volumes'][0])>1e-6
    assert np.ptp(np.asarray(r['stages'][0])[wet])<1e-5


def test_a_marl_floor_inside_a_limestone_rim_keeps_surface_inventory():
    m=fixture(1);s=m.state();s['nodes'][:,2]=120.;s['nodes'][:,3]=0;s['nodes'][:,7:10]=0
    cell=21;center=int(s['triangles'][s['triangles'][:,3]==cell][0,0]);s['nodes'][center,2]=100.
    s['strat'].update(t_cap=0.,t_sed=1000.,t_gab=1000.,bed_lime=10.,bed_marl=10.,bed_phase=0.)
    s['nodes'][:,4]=s['nodes'][:,2]+5.;s['nodes'][center,4]=115.
    m=_core.local_mesh_restore(s);assert m.node_lith()[center]==2
    w=forcing(1);w['rain_mm']=[0.];w['initial_level_z']=110.
    r=m.water(w,water_config(),[0],max_step_seconds=86400.)
    assert r['initial']>1000.
    assert r['final']==pytest.approx(r['initial'],abs=1e-6)
    assert abs(r['residual'])<1e-6


def test_small_return_springs_own_storage_below_the_stream_threshold():
    m=fixture(1);s=m.state();s['strat'].update(t_cap=0.,t_sed=1000.,t_gab=1000.,bed_lime=10.,bed_marl=10.,bed_phase=0.)
    s['nodes'][:,3]=0;s['nodes'][:,4]=s['nodes'][:,2]+5.;s['nodes'][:,7:10]=0
    cell=21;center=int(s['triangles'][s['triangles'][:,3]==cell][0,0]);s['nodes'][center,4]=s['nodes'][center,2]+15.
    m=_core.local_mesh_restore(s);w=forcing(1);w['rain_mm']=[0.];w['day_seconds']=1.
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['hydro']['stream_min_km2']=1000.
    r=m.water(w,_core.make_config(flat_config(c)),[0],initial_depth=.1,max_step_seconds=1.)
    assert r['initial']>0
    assert abs(r['residual'])<1e-6


def backed_up_limestone_fixture():
    m=fixture(1);s=m.state();nodes=s['nodes'];nodes[:,2]=140.;nodes[:,3]=0;nodes[:,7:10]=0
    nodes[:,4]=nodes[:,2]+15.
    cell=21;vertices=np.unique(s['triangles'][s['triangles'][:,3]==cell,:3]);center=int(s['triangles'][s['triangles'][:,3]==cell][0,0])
    nodes[vertices,2]=120.;nodes[center,2]=100.;nodes[vertices,4]=nodes[vertices,2]+5.
    s['strat'].update(t_cap=0.,t_sed=1000.,t_gab=1000.,bed_lime=10.,bed_marl=10.,bed_phase=0.)
    return _core.local_mesh_restore(s).hydraulic_mesh(),vertices,cell


def geometry_volume(faces):
    wet=_core.watershed_wet_faces(np.ascontiguousarray(faces))[:,2:].reshape(-1,3,4)
    a,b,c=wet[:,0],wet[:,1],wet[:,2]
    area=abs((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))*.5
    return float(np.sum(area*np.mean(wet[:,:,3]-wet[:,:,2],axis=1)))


def test_return_pressure_counts_the_flooded_limestone_surface_volume():
    m,_,cell=backed_up_limestone_fixture();w=forcing(1);w.update(rain_mm=[0.],initial_level_z=130.,day_seconds=1.)
    r=m.water(w,water_config(),[0],max_step_seconds=1.)
    expected=geometry_volume(m.geometry([130.]*len(m.state()['cell_metrics'])))
    assert r['conduit_return'][cell]>=0
    assert r['initial']==pytest.approx(expected,abs=1e-6)
    assert r['volumes'][0][cell]>100000.
    assert r['final']==pytest.approx(r['initial'],abs=1e-6)
    assert geometry_volume(m.geometry(r['stages'][0]))==pytest.approx(r['final'],abs=1e-6)
    assert r['max_surface_balance_error']<1e-6
    assert r['max_junction_balance_error']<1e-6


def test_a_blocked_spring_does_not_drain_surface_water_back_into_its_conduit():
    m,_,cell=backed_up_limestone_fixture();w=forcing(1);w.update(rain_mm=[0.],initial_level_z=130.,day_seconds=1.)
    saved={}
    def save(day,hi,volume,active,step,low,seconds):
        if seconds==1.:saved.update(active=active.tolist(),step=step)
    base=m.water(w,water_config(),[0],max_step_seconds=1.,day_frame=save)
    spring=int(base['conduit_return'][cell]);hi=np.array(base['stages'][0]);low=np.array(base['stages_low'][0]);vol=np.array(base['volumes'][0])
    hi[spring]=135.;low[spring]=0.
    faces=m.geometry(hi.tolist());owner=m.state()['triangles'][:,3];vol[spring]=geometry_volume(faces[owner==spring])
    w.pop('initial_level_z');w.update(initial_volumes=vol,initial_head_hi=hi,initial_head_lo=low,initial_active=saved['active'],initial_step_seconds=saved['step'])
    r=m.water(w,water_config(),[0],max_step_seconds=1.)
    is_spring=(r['ground_from']>=len(vol))&(r['ground_to']==spring)
    assert np.count_nonzero(is_spring)==1
    assert np.all(r['mean_ground_transfer_m3s'][is_spring]>=0)
    assert np.max(abs(r['mean_ground_transfer_m3s'][is_spring]))<1e-6
    assert r['stages'][0][cell]<r['stages'][0][spring]
    assert abs(r['residual'])<1e-6


def test_conduit_checkpoint_and_accepted_substep_minima_preserve_surface_inventory():
    m,vertices,cell=backed_up_limestone_fixture();s=m.state();s['nodes'][vertices,8]=1000.;m=_core.local_mesh_restore(s)
    w=forcing(3);w.update(rain_mm=[15.,30.,5.],initial_level_z=130.);saved={}
    def save(day,hi,volume,active,step,low,seconds):
        if day==0 and seconds==86400.:saved.update(active=active.tolist(),step=step)
    full=m.water(w,water_config(),[0,2],max_step_seconds=21600.,day_frame=save)
    assert full['minimum_sampled_states']>3
    for volume in full['volumes']:assert np.all(full['minimum_volume']<=np.asarray(volume)+1e-7)
    assert geometry_volume(m.geometry(full['minimum_stage']))==pytest.approx(float(sum(full['minimum_volume'])),abs=1e-5)
    w.pop('initial_level_z');w.update(start_day=1,initial_volumes=np.array(full['volumes'][0]),initial_head_hi=np.array(full['stages'][0]),initial_head_lo=np.array(full['stages_low'][0]),initial_active=saved['active'],initial_step_seconds=saved['step'])
    resumed=m.water(w,water_config(),[2],max_step_seconds=21600.)
    assert resumed['final']==pytest.approx(full['final'],rel=1e-7,abs=1e-6)
    assert geometry_volume(m.geometry(resumed['stages'][0]))==pytest.approx(resumed['final'],abs=1e-5)
    assert abs(resumed['residual'])<1e-5


def test_unresolved_coastal_runoff_is_an_explicit_zero_stock_boundary():
    m=fixture(1)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['hydro']['stream_min_km2']=1000.
    r=m.water(forcing(2),_core.make_config(flat_config(c)),[1],max_step_seconds=21600.)
    assert r['input']>0
    assert r['final']==0.
    assert float(sum(r['direct_runoff_outlet_m3']))==pytest.approx(r['input'],abs=1e-6)
    assert r['outlet']==pytest.approx(r['input'],abs=1e-6)


def test_inactive_hillslope_supply_and_conduit_exports_do_not_duplicate_water():
    m=fixture(1);s=m.state();s['nodes'][:,3]=0;s['nodes'][:,4]=s['nodes'][:,2]+5.
    s['strat'].update(t_cap=0.,t_sed=1000.,t_gab=1000.,bed_lime=10.,bed_marl=10.,bed_phase=0.)
    center=int(s['triangles'][s['triangles'][:,3]==21][0,0]);s['nodes'][center,4]=s['nodes'][center,2]+15.
    m=_core.local_mesh_restore(s)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as stream:c=tomllib.load(stream)['island']
    c['hydro']['stream_min_km2']=1000.
    r=m.water(forcing(4),_core.make_config(flat_config(c)),[3],max_step_seconds=21600.)
    assert r['input']>0 and float(sum(r['ground_external_m3']))>0
    assert abs(r['residual'])<1e-5
    assert r['max_surface_balance_error']<1e-5
    assert r['max_junction_balance_error']<1e-5
    assert geometry_volume(m.geometry(r['stages'][0]))==pytest.approx(r['final'],abs=1e-5)


def test_flooded_study_divide_requests_expansion_instead_of_blocking_water():
    m=fixture(1);s=m.state();s['nodes'][:,2]=100.;s['nodes'][:,3]=0;s['nodes'][:,7:10]=0
    m=_core.local_mesh_restore(s);w=forcing(1);w.update(rain_mm=[0.],day_seconds=1.,initial_level_z=110.,study_points=s['cell_metrics'][0,:2].tolist())
    with pytest.raises(RuntimeError,match='expand_basins='):
        m.water(w,water_config(),[0],max_step_seconds=1.)


def test_pressure_flux_keeps_sub_ulp_head_differences_at_world_elevation():
    reference=_core.local_water_precision_probe(0.)
    shifted=_core.local_water_precision_probe(1e6)
    assert reference[0]>0
    assert shifted==pytest.approx(reference,rel=1e-12,abs=1e-20)


def test_disconnected_pockets_do_not_share_one_storage_level():
    m=fixture(1);s=m.state();s['nodes'][:,2]=100.;s['nodes'][:,3]=0
    cell=21;tri=s['triangles'][s['triangles'][:,3]==cell];center=int(tri[0,0]);s['nodes'][center,2]=120.
    rim=s['cell_vertices'][s['cell_offsets'][cell]:s['cell_offsets'][cell+1]];s['nodes'][rim[[0,2]],2]=80.
    before=_core.local_mesh_restore(s);split=before.hydraulic_mesh();after=split.state()
    assert after['hydraulic_split_cells']>0
    assert len(after['cell_metrics'])>len(s['cell_metrics'])
    assert np.array_equal(after['nodes'],s['nodes'])
    assert np.array_equal(after['triangles'][:,:3],s['triangles'][:,:3])
    assert sum(after['cell_metrics'][:,2])==pytest.approx(sum(s['cell_metrics'][:,2]),abs=1e-6)
    assert np.array_equal(split.hydraulic_mesh().state()['triangles'],after['triangles'])


def test_seepage_counts_the_wet_floor_material_and_excludes_dry_rim():
    m=fixture(1);s=m.state();s['nodes'][:,2]=120.;s['nodes'][:,3]=0;s['nodes'][:,7:10]=0
    cell=21;center=int(s['triangles'][s['triangles'][:,3]==cell][0,0]);s['nodes'][center,2]=100.
    s['strat'].update(t_cap=0.,t_sed=1000.,t_gab=1000.,bed_lime=10.,bed_marl=10.,bed_phase=0.)
    s['nodes'][:,4]=s['nodes'][:,2]+5.;s['nodes'][center,4]=115.
    m=_core.local_mesh_restore(s);w=forcing(1);w.update(rain_mm=[0.],initial_level_z=105.,seep_m_day=[0.,.1,.001,0.,0.,0.])
    r=m.water(w,water_config(),[0],max_step_seconds=86400.)
    area=s['cell_metrics'][cell,2];euler_bound=area*(5/20)**2*.001
    # On this conical floor dV/dt=-K*A(V) gives d(depth)/dt=-K.
    # Explicit wet-area steps approach that solution from the Euler bound.
    exact=area/(3*20**2)*(5**3-(5-.001)**3)
    assert exact-1e-7<=r['seep']<=euler_bound+1e-7
    assert r['initial']-r['final']==pytest.approx(r['seep'],abs=1e-6)


def test_limestone_vertices_do_not_hide_an_interior_marl_band():
    m=fixture(1);s=m.state();s['nodes'][:,2]=120.;s['nodes'][:,3]=0;s['nodes'][:,7:10]=0
    cell=21;center=int(s['triangles'][s['triangles'][:,3]==cell][0,0]);s['nodes'][center,2]=100.
    s['strat'].update(t_cap=0.,t_sed=1000.,t_gab=1000.,bed_lime=10.,bed_marl=10.,bed_phase=0.)
    s['nodes'][:,4]=s['nodes'][:,2]+25.;s['nodes'][center,4]=105.
    m=_core.local_mesh_restore(s);assert np.all(m.node_lith()==1)
    w=forcing(1);w.update(rain_mm=[0.],initial_level_z=110.)
    r=m.water(w,water_config(),[0],max_step_seconds=86400.)
    assert r['initial']>1000.
    assert r['final']==pytest.approx(r['initial'],abs=1e-6)


def test_game_moment_and_midday_snapshots_use_their_actual_water_stock():
    m=fixture(1);s=m.state();x=s['nodes'][:,0];z=s['nodes'][:,1]
    s['nodes'][:,2]=100.+.0008*((x-350.)**2+(z-350.)**2);s['nodes'][:,3]=0;s['nodes'][:,7]=0;s['nodes'][:,9]=0
    m=_core.local_mesh_restore(s);w=forcing(1);w.update(initial_level_z=110.,moment_day=0,moment_seconds=27000.)
    frames=[]
    def frame(day,stage,volume,active,step,low,seconds):frames.append((seconds,float(sum(volume))))
    r=m.water(w,water_config(),[0],max_step_seconds=21600.,day_frame=frame)
    assert [f[0] for f in frames]==[43200.,86400.]
    assert r['moment_day']==0 and r['moment_seconds']==27000.
    assert r['initial']<sum(r['moment_volume'])<frames[0][1]<r['final']
    assert r['final']-r['initial']==pytest.approx(r['input'],abs=1e-6)


def test_flat_initial_volume_is_independent_of_absolute_height_rounding():
    m=fixture(1);s=m.state();datum=857.2275312161053
    s['nodes'][:,2]=datum;s['nodes'][:,3]=0;s['nodes'][:,4]=datum+100.;s['nodes'][:,7:10]=0
    m=_core.local_mesh_restore(s);w=forcing(1);w.update(rain_mm=[0.],day_seconds=1.)
    r=m.water(w,water_config(),[0],initial_depth=.001,max_step_seconds=1.)
    assert r['initial']==pytest.approx(float(sum(s['cell_metrics'][:,2]))*.001,abs=1e-9)
