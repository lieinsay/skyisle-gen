"""Independent geometry, finite-material and mass-balance checks for local formation trials."""
import heapq
from pathlib import Path
import tomllib

import numpy as np
import pytest

from test_local_watershed import _core, config, fixture, flat_config, forcing


def rectangular_survey():
    station = np.arange(5) * 12.
    x = np.array([-4., -2., 0., 2., 4.])
    z = 100. - .01 * station[:, None] + .4 * np.abs(x[None, :])
    ids = np.arange(z.size)
    survey = dict(station=station, x=x, area=np.full(z.size, 24.), rock=z.ravel(),
                  soil=np.full(z.size, .3), immobile=np.full(z.size, .2), carbonate=np.zeros(z.size),
                  sample_node=np.repeat(ids[:, None], 3, axis=1), sample_weight=np.tile([1., 0., 0.], (z.size, 1)),
                  owner_offsets=np.arange(z.size+1), owner_node=ids, owner_area=np.full(z.size, 24.))
    options = dict(discharge=np.array([1.]), frequency=np.array([1.]), manning=.035, grain_m=.01, skin_fraction=.7,
                   gravel_porosity=.4, mineral_porosity=.4, seconds_per_year=336.*86400.,
                   bedload_supply_m3yr=8., carbonate_kg_m3=.2, equilibrium_kg_m3=.1,
                   mineral_transfer_m_s=1e-7, upstream_activated_fraction=.5, outlet_slope=.01,
                   mineral_wear_m3_j=0., move_gravel=True, record_stages=True)
    return survey, options


def test_reach_stock_and_solute_close_across_gain_loss_and_dry_station():
    survey, options = rectangular_survey()
    q = np.array([0., 1.5, 0., .8, .3]); options['local_discharge'] = q
    result = _core.form_reach_landform(survey, options, .005, .005, .05)
    kg_in = (1.5 + .8) * options['carbonate_kg_m3'] * options['seconds_per_year'] * .005
    assert result['mineral_in_kg'] == pytest.approx(kg_in)
    assert result['mineral_precipitated_m3'] > 0
    assert abs(result['mineral_residual']) < 1e-9
    assert abs(result['gravel_residual']) < 1e-9
    assert np.all(result['soil'] >= survey['immobile'] - 1e-10)


def test_standard_step_respects_datum_and_uniform_normal_stage():
    data, options = rectangular_survey(); station, x, z = data['station'], data['x'], data['rock']
    def profile(heights):
        return _core.survey_reach_water(station, x, heights, 1., options['manning'], options['outlet_slope'])
    a, b = profile(z), profile(z + 10000.)
    np.testing.assert_allclose(b['stage'] - a['stage'], 10000., atol=2e-7, rtol=0)
    np.testing.assert_allclose(a['velocity'] * a['area'], 1., atol=1e-10)
    np.testing.assert_allclose(np.diff(a['stage']), -.12, atol=1e-6)


@pytest.mark.parametrize('mode', ['mixed_strips', 'stream_tubes'])
@pytest.mark.parametrize('integrated', [False, True])
def test_gravel_lanes_close_stock_at_a_dry_receiving_section(mode, integrated):
    survey, options = rectangular_survey()
    survey['immobile'] = survey['soil'].copy()
    options.update(gravel_routing=mode, integrate_strip_capacity=integrated, area_sections=True,
                   discharge=np.array([15.]), local_discharge=np.array([15., 15., 0., 0., 0.]), measured_solid_inflow=True,
                   bedload_supply_m3yr=460., tributary_solid_m3yr=np.array([0., 20., 0., 0., 0.]))
    r = _core.form_reach_landform(survey, options, .002, .002, .03)
    assert r['gravel_in'] == pytest.approx(.96)
    assert r['gravel_out'] == 0.
    assert np.min(r['soil'] - survey['immobile']) >= -1e-12
    assert (r['soil'] - survey['soil']) @ survey['area'] * .6 == pytest.approx(.96)
    assert abs(r['gravel_residual']) < 1e-10


def test_flow_tubes_preserve_bank_of_origin_across_an_unchanged_survey():
    survey, options = rectangular_survey()
    count = len(survey['x']); stock = np.zeros((len(survey['station']), count))
    stock[0, 1] = .20
    total_bed = (100. - .02 * survey['station'][:,None]) + np.zeros_like(stock)
    survey.update(rock=(total_bed-stock).ravel(),soil=stock.ravel(),immobile=np.zeros(stock.size))
    options.update(area_sections=True, discharge=np.array([30.]), local_discharge=np.array([30., 30., 30., 30., 0.]),
                   downstream_stage=np.array([99.1]), bedload_supply_m3yr=0., mineral_transfer_m_s=0.)
    options['gravel_routing'] = 'stream_tubes'
    routed = _core.form_reach_landform(survey,options,.0001,.0001,.5)
    options['gravel_routing'] = 'mixed_strips'
    mixed = _core.form_reach_landform(survey,options,.0001,.0001,.5)
    assert routed['soil'].reshape(stock.shape)[-1,1] > 0.
    assert routed['soil'].reshape(stock.shape)[-1,3] == pytest.approx(0.,abs=1e-11)
    assert mixed['soil'].reshape(stock.shape)[-1,3] > 0.
    for r in (routed,mixed):assert abs(r['gravel_residual']) < 1e-10


def test_compressed_exterior_gives_same_spill_after_changing_interior():
    m = fixture(2); state = m.state(); n = state['nodes']; xy = n[:, :2]
    n[:, 2] = 100. + .0001*np.sum((xy - 350.)**2, axis=1); n[:, 3] = 0.
    m = _core.local_mesh_restore(state); ids = np.flatnonzero(np.linalg.norm(xy - 350., axis=1) < 160.)
    graph = m.reach_drainage_support(ids); adjacent = [[] for _ in range(graph['drain_vertices'])]
    for (i, j), h in zip(graph['drain_edges'], graph['drain_saddle']):
        adjacent[i].append((j, h)); adjacent[j].append((i, h))
    n[ids[::4], 2] += 14.; n[ids[1::4], 2] -= 3.; changed = _core.local_mesh_restore(state)
    outlet = graph['drain_outlet']; best = np.full(len(adjacent), np.inf); best[outlet] = -np.inf
    queue = [(-np.inf, outlet)]
    while queue:
        level, k = heapq.heappop(queue)
        if level != best[k]: continue
        for i, saddle in adjacent[k]:
            head = max(level, saddle, n[ids[i], 2] if i<len(ids) else -np.inf)
            if head < best[i]: best[i] = head; heapq.heappush(queue, (head, i))
    expected = [changed.depression_at(int(i))['spill_level_m'] for i in ids]
    np.testing.assert_allclose(best[:len(ids)], expected, rtol=0, atol=1e-8)


def test_two_rock_reconstructions_cannot_create_unsupported_detail():
    state = fixture(2).state(); state['hydraulic'] = False; n = state['nodes']; original = n[:,2].copy()
    a = np.where(np.arange(len(n))%2, 2., -2.); b = np.where(np.arange(len(n))%3, a*.5, -a)
    m = _core.local_mesh_restore(state); info = m.common_early_rock(original+a, original+b)
    dz = m.state()['nodes'][:,2] - original
    assert info['changed_nodes'] > 0 and abs(dz @ n[:,6]) < 1e-6
    assert np.all(dz[a*b <= 0] == 0) and np.all(dz[n[:,12]>0] == 0)
    assert np.all(np.abs(dz) <= np.minimum(abs(a), abs(b))+1e-9)


def test_independent_rock_band_checks_native_samples_and_conserves_rock():
    state=fixture(2).state();state['hydraulic']=False
    nodes=state['nodes'];x,z=nodes[:,:2].T
    plane=115.+x*.01-z*.02
    nodes[:,2]=plane
    fine_z,fine_x=np.indices((17,17))*50.
    # The finer survey has a regional datum/tilt relative to the source.
    fine=145.+fine_x*.04-fine_z*.02
    top=np.full_like(fine,200.);land=np.ones_like(fine,dtype=np.int16)
    args=(fine,top,land,0.,0.,50.,50.,50.,True,True)
    mesh=_core.local_mesh_restore(state)
    mesh.condition_early_rock(*args)
    np.testing.assert_allclose(mesh.state()['nodes'][:,2],plane,atol=1e-9)
    high=(x==350.) & (z==350.);low=(x==450.) & (z==350.)
    nodes[high,2]+=12.;nodes[low,2]-=12.
    mesh=_core.local_mesh_restore(state)
    report=mesh.condition_early_rock(*args)
    change=mesh.state()['nodes'][:,2]-nodes[:,2]
    assert change[high].item() < -1. and change[low].item() > 1.
    assert abs(change@nodes[:,6])<1e-6 and abs(report['residual_m3'])<1e-6
    np.testing.assert_array_equal(change[nodes[:,12]!=0],0.)


def test_lake_rock_survey_preserves_each_native_columns_budget_and_buried_ground():
    state=fixture(2).state();state['hydraulic']=False;n=state['nodes']
    mesh=_core.local_mesh_restore(state)
    first=n[:,2]+np.where(np.arange(len(n))%2==0,2.,-2.)
    second=n[:,2]+.5*(first-n[:,2])
    pilot=mesh.state();bed=pilot['nodes'];xy=bed[:,:2]
    bed[:,2]=100.+.0001*((xy-350.)**2).sum(1);bed[:,3]=0.
    buried=(xy[:,0]<250.);bed[buried,3]=15.
    result=mesh.condition_exposed_basin_rock(first,second,_core.local_mesh_restore(pilot),.1)
    change=mesh.state()['nodes'][:,2]-n[:,2]
    assert result['changed_nodes'] and abs(result['residual_m3'])<1e-6
    np.testing.assert_allclose(change[buried],0.,atol=1e-10)
    np.testing.assert_allclose(np.bincount(n[:,11].astype(int),weights=change*n[:,6]),0.,atol=1e-6)
    dry=_core.local_mesh_restore(state)
    dry.condition_exposed_basin_rock(first,second,_core.local_mesh_restore(state),.1)
    np.testing.assert_array_equal(dry.state()['nodes'][:,2],n[:,2])


def test_exposed_source_rock_on_a_dry_slope_uses_only_its_own_column():
    state = fixture(2).state()
    state['hydraulic'] = False
    n = state['nodes']
    n[:, 2] = 120. + .02 * n[:, 0]
    n[:, 3] = np.where(n[:, 0] < 250., 10., 0.)
    rock = n[:, 2]
    proposal = np.where(np.arange(len(n)) % 2, -2., 2.)
    unpaired = n[:, 11] == n[len(n)//2, 11]
    proposal[unpaired] = 2.
    first, second = rock + proposal, rock + .5 * proposal
    disagree = np.arange(len(n)) % 7 == 0
    second[disagree] = rock[disagree] - proposal[disagree]
    coverage = (np.arange(len(n)) % 5 != 0).astype(np.uint8)

    mesh = _core.local_mesh_restore(state)
    report = mesh.condition_exposed_source_rock(first, second, .1, coverage)
    after = mesh.state()['nodes']
    change = after[:, 2] - rock
    assert report['changed_nodes'] and np.max(abs(change)) > .9
    assert np.all(abs(change) <= 1. + 1e-9)
    np.testing.assert_array_equal(change[disagree | unpaired | (n[:, 12] != 0) | (coverage == 0)], 0.)
    np.testing.assert_allclose(change[n[:, 3] > 0], 0., atol=1e-9)
    np.testing.assert_allclose(np.bincount(n[:, 11].astype(int), weights=change*n[:, 6]), 0., atol=1e-6)
    np.testing.assert_array_equal(after[:, 3:], n[:, 3:])


def test_accepted_sediment_is_passive_for_water_and_respects_finite_stock():
    m = fixture(1); s = m.state(); n = s['nodes']; nc = len(s['cell_metrics'])
    w = dict(forcing(1), duration_seconds=50., moment_day=0, moment_seconds=50.)
    options = dict(sediment_cells=np.arange(nc), sediment_feed_faces=np.empty(0,int), immobile_soil_m=n[:,3]-.02,
                   grain_m=.001, skin_fraction=.7, feed_solid_m3_per_water_m3=0.)
    before = m.water(w, config(), [], initial_depth=.8, max_step_seconds=25.)
    after = m.water(dict(w, **options), config(), [], initial_depth=.8, max_step_seconds=25.)
    np.testing.assert_array_equal(before['moment_volume'], after['moment_volume'])
    dz = after['sediment_change_m']; solid = 1.-s['porosity']
    assert after['sediment_routed_m3'] > 0 and np.all(dz>=-.02-1e-9)
    assert abs(dz@n[:,6]*solid+after['sediment_out_m3'])<1e-7
    assert abs(after['sediment_residual_m3'])<1e-7
    options['immobile_soil_m']=n[:,3].copy()
    locked=m.water(dict(w,**options),config(),[],initial_depth=.8,max_step_seconds=25.)
    np.testing.assert_array_equal(locked['sediment_change_m'], np.zeros(len(n)))


def test_slope_stores_close_water_and_solids_for_wet_and_dry_material():
    m=fixture(1); state=m.state(); n=state['nodes']; n[:,2]=50.+.57*n[:,0]; n[:,3]=2.; n[:,7]=n[:,8]; n[:,10]=.9
    m=_core.local_mesh_restore(state); w=forcing(3); w['rain_mm']=[300.]*3
    material=dict(cohesion_pa=0.,friction_deg=34.,conductivity_m_s=1e-4,specific_yield=.2,
                  grain_density=2650.,tolerance_m=.0001,recharge_scale=1.,subdivisions_per_day=2)
    rain=m.colluvial_storm(config(),w,material); rainless=m.colluvial_storm(config(),dict(w,rain_mm=[0.]*3),material)
    assert max(rain['peak_saturation'])>max(rainless['peak_saturation'])
    assert rain['wet_solid_transfer_m3']>rainless['wet_solid_transfer_m3']
    for r in (rain,rainless):
        assert abs(r['water_residual_m3'])<1e-6 and abs(r['solid_residual_m3'])<1e-5


def test_curved_rock_banks_release_and_route_actual_material():
    row, col=np.indices((7,7)); z=160.-4*row+1.7*(col-3.-1.3*np.sin(row))**2
    state=fixture(2,height=z).state();state['nodes'][:,3]=0.;mesh=_core.local_mesh_restore(state);base=state['nodes']
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as source:
        project=tomllib.load(source)['island']
    cfg=flat_config(project);cfg['num'].update({'hydro.stream_min_km2':.001,'surface.window_yr':1000.,
        'surface.dt_yr':50.,'surface.slide_return_yr':0.,'local.lateral_mode':2.,'local.lateral_support_m':65.})
    ledger=mesh.evolve(_core.make_config(cfg),42,None); after=mesh.state()['nodes']
    assert ledger['lateral_contacts']>0 and ledger['lateral_rock_m3']>0
    cfg['vec'].update({'local.forming_flow_factors':[.5,1.5],'local.forming_flow_weights':[.5,.5]})
    legacy=_core.local_mesh_restore(state).evolve(_core.make_config(cfg),42,None)
    cfg['num']['watershed.river_banks']=1.
    varied=_core.local_mesh_restore(state).evolve(_core.make_config(cfg),42,None)
    assert varied['lateral_rock_m3']!=pytest.approx(legacy['lateral_rock_m3'],abs=1e-10)
    assert ledger['lateral_fines_m3']<=ledger['lateral_rock_m3']+ledger['lateral_loose_m3']
    assert abs(ledger['residual'])<1e-5 and np.all(after[:,2]>=base[:,5]-1e-9)


def test_direct_alluvium_only_counts_preserved_emplacement():
    state=fixture(2).state();nodes=state['nodes'];nodes[:,2]=80.+.0004*np.sum((nodes[:,:2]-350.)**2,axis=1)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as source:
        cfg=flat_config(tomllib.load(source)['island'])
    cfg['num'].update({'surface.window_yr':1000.,'surface.dt_yr':25.,'local.loose_repose':1.})
    plain=_core.local_mesh_restore(state);plain.evolve(_core.make_config(cfg),42,None)
    cfg['num']['local.trace_direct_alluvium']=1.;labeled=_core.local_mesh_restore(state)
    ledger=labeled.evolve(_core.make_config(cfg),42,None);final=labeled.state()['nodes'];tag=ledger['direct_alluvium_m']
    np.testing.assert_array_equal(plain.state()['nodes'],final)
    assert ledger['labeled_solid_added_m3']>0 and np.all(tag>=0) and np.all(tag<=final[:,3]+1e-10)
    assert tag@final[:,6]*(1-labeled.state()['porosity'])==pytest.approx(ledger['labeled_solid_added_m3']-ledger['labeled_solid_removed_m3'],abs=1e-7)


def test_secondary_current_reverses_with_the_bend_without_creating_gravel():
    survey,options=rectangular_survey();width=len(survey['x']);rows=len(survey['station']);rock=survey['rock'].reshape(rows,width)
    rock[:,1:4]=rock[:,2,None];options.update(discharge=np.array([8.]),secondary_flow_factor=7.,grain_friction_tangent=.7)
    results=[]
    for curvature in (-.02,.02):
        r=_core.form_reach_landform(dict(survey,curvature_per_m=np.full(rows,curvature)),options,.00001,.00001,.05)
        assert r['transverse_solid_m3']>0 and abs(r['gravel_residual'])<1e-8
        results.append(r['soil'].reshape(rows,width))
    np.testing.assert_allclose(results[0],results[1][:,::-1],atol=1e-8)


def test_sediment_delivered_to_a_pond_is_kept_after_the_inlet_slows():
    survey,options=rectangular_survey();options.update(discharge=np.array([.02]),grain_m=.2,
        measured_solid_inflow=True,bedload_supply_m3yr=20.,tributary_solid_m3yr=np.array([0.,0.,8.,0.,0.]))
    r=_core.form_reach_landform(survey,options,.1,.1,.05)
    assert r['gravel_in']==pytest.approx(2.8) and r['gravel_from_tributaries_m3']==pytest.approx(.8)
    assert r['gravel_out']==0 and np.all(r['soil']>=survey['soil'])
    assert np.dot(r['soil']-survey['soil'],survey['area'])*.6==pytest.approx(2.8)


def test_migrating_reach_checkpoint_never_spends_a_partially_routed_load():
    survey,options=rectangular_survey();options.update(discharge=np.array([.02]),grain_m=.2,measured_solid_inflow=True,
        checkpoint_on_migration=True,bedload_supply_m3yr=20.,tributary_solid_m3yr=np.array([0.,0.,8.,0.,0.]))
    survey['owner_area'][10:15]=0.
    r=_core.form_reach_landform(survey,options,.1,.1,.05)
    assert r['migration_station']==2 and r['years']==0 and r['gravel_in']==r['gravel_out']==0
    np.testing.assert_array_equal(r['soil'],survey['soil'])


def test_batched_flux_matches_each_physical_interface():
    m=fixture(1);s=m.state();ids=np.flatnonzero(s['faces'][:,1]>=0)[:8];a,b=s['faces'][ids,:2].T
    h=m.dry_levels()+.4;zero=np.zeros(len(ids));got=m.face_discharges(ids,h[a],zero,h[b],zero,.035)
    expected=[m.face_flux(int(k),h[i],0.,h[j],0.,.035)[0] for k,i,j in zip(ids,a,b)]
    np.testing.assert_array_equal(got,expected)


def test_hydraulic_area_strips_only_store_on_owned_ground():
    survey,options=rectangular_survey();options.update(discharge=np.array([.05]),grain_m=.2,area_sections=True,
        measured_solid_inflow=True,bedload_supply_m3yr=10.,mineral_transfer_m_s=0.)
    width=len(survey['x']);survey['owner_area'][2::width]=0.;survey['rock'][2::width]-=10.
    expected_floor=survey['rock'].reshape(-1,width)[:,1]+.3
    r=_core.form_reach_landform(survey,options,.05,.05,.05)
    assert r['gravel_in']==pytest.approx(.5) and abs(r['gravel_residual'])<1e-8
    assert np.all(r['stages']>expected_floor) and np.all(r['soil'][2::width]==survey['soil'][2::width])


def test_shallow_carbonate_reaction_is_bounded_and_integrates_the_rate_switch():
    after=_core.carbonate_remaining_deficit
    assert after(0.,3.)==0 and after(1.,0.)==1.
    assert after(.5,np.log(5))==pytest.approx(.1)
    assert after(.1,1.)==pytest.approx(.1/np.cbrt(4.))
    assert after(.7,3.)==pytest.approx(after(after(.7,.5),2.5))
    with pytest.raises(ValueError):after(-.1,.5)


def test_contact_dissolution_cannot_lower_noncarbonate_or_overdraw_solute():
    state=fixture(2).state();n=state['nodes'];n[:,2]=100.+.04*n[:,0]+.01*abs(n[:,1]-350.);n[:,3]=.6
    band=(n[:,0]>=250)&(n[:,0]<=450);n[:,4]=n[:,2]+np.where(band,5.,15.)
    state['strat'].update(t_sed=1000.,bed_lime=10.,bed_marl=10.);m=_core.local_mesh_restore(state)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as source:cfg=flat_config(tomllib.load(source)['island'])
    cfg['num'].update({'surface.karst':1.,'surface.window_yr':10.,'surface.dt_yr':1.,'hydro.stream_min_km2':0.,'local.passage_side_m':1.21,
        'local.passage_manning_n':.035,'local.covered_flux_m_s':6.5e-6,'local.seconds_per_year':336*86400.,'local.epikarst_equilibrium_kg_m3':.2,'local.epikarst_flux_kg_m2_s':4e-8})
    cfg['vec'].update({'local.forming_flow_factors':[.5,1.5],'local.forming_flow_weights':[.5,.5]});r=m.evolve(_core.make_config(cfg),42,None)
    assert r['contact_solution_dissolved_m3']>0 and r['contact_solution_captured_m3']>0
    assert abs(r['residual'])<1e-5 and r['max_contact_solute_error_kg']<1e-5
    assert np.all(r['contact_solution_lowering_m'][~band]==0.)


def test_feeder_uses_the_same_actual_wet_interface_as_the_water_flux():
    m=fixture(1);s=m.state();f=int(np.flatnonzero(s['faces'][:,1]>=0)[0]);_,_,i,j=s['faces'][f];z=s['nodes'][:,2:4].sum(1)
    up=max(z[i],z[j])+1.;tail=up-.1;Q=np.array([8.,-8.,.01]);a=np.array([up,tail,up]);b=np.array([tail,up,min(z[i],z[j])-.1])
    o=m.gravel_on_faces(np.array([f,f,f]),a,b,Q,.001,.035,.7)
    assert o[0,0]==pytest.approx(-o[1,0]) and o[0,1]==pytest.approx(o[1,1])
    assert o[0,2]==o[1,2]==1 and o[2,0]==0 and o[2,2]==0 and o[2,3]==1


def test_time_integrated_feeder_is_passive_and_matches_accepted_water():
    m=fixture(1);s=m.state();ids=np.arange(len(s['faces']));sign=np.where(ids%2,1,-1)
    w=dict(forcing(1),duration_seconds=50.,moment_day=0,moment_seconds=50.)
    a=m.water(w,config(),[],initial_depth=.8,max_step_seconds=25.)
    b=m.water(dict(w,bedload_gauge_faces=ids,bedload_gauge_signs=sign,grain_m=.001,skin_fraction=.7),config(),[],initial_depth=.8,max_step_seconds=25.)
    np.testing.assert_array_equal(a['moment_volume'],b['moment_volume']);np.testing.assert_array_equal(b['bedload_gauge_days'],[0]);row=b['bedload_gauge_totals'][0]
    assert row[0]==pytest.approx(50.) and row[1]==pytest.approx((a['mean_transfer_m3s'][ids]@sign)*50.)
    assert row[2]+row[3]>0 and row[5]>0 and row[8]>=0


def test_washload_is_attributed_where_it_enters_the_river():
    m=fixture(2);s=m.state();s['nodes'][:,3]=0.;m=_core.local_mesh_restore(s)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as source:cfg=flat_config(tomllib.load(source)['island'])
    cfg['num'].update({'surface.window_yr':1.,'surface.dt_yr':1.,'local.record_final_fines':1.,'surface.slide_return_yr':0.})
    r=m.evolve(_core.make_config(cfg),42,None);rates=r['final_washload_source_m3yr']
    assert np.all(rates>=0) and r['fines_out']>0 and rates.sum()==pytest.approx(r['fines_out'],abs=1e-7)


def test_real_gravel_avalanche_keeps_the_immobile_bank_and_all_solid_mass():
    m=fixture(2,height=np.full((7,7),100.));s=m.state();n=s['nodes'];floor=n[:,3].copy();soil=floor.copy();k=int(np.argmin(np.linalg.norm(n[:,:2]-350.,axis=1)));soil[k]+=90.
    r=m.settle_gravel(soil,floor,np.array([k]),38.,.001);final=r['soil'];assert r['transferred_m3']>0 and final[k]<soil[k] and np.all(final>=floor)
    assert (final-soil)@n[:,6]*(1-s['porosity'])+r['export_m3']==pytest.approx(0,abs=1e-7)
    assert abs(r['residual_m3'])<1e-7 and r['remaining_excess_m']<=.00100001
    np.testing.assert_array_equal(m.state()['nodes'],n)


def test_forming_gravel_cannot_build_a_steep_unsupported_sill():
    s,f=rectangular_survey();nr=len(s['station']);nx=len(s['x']);n=nr*nx;edges=[[i*nx+j,i*nx+j+1] for i in range(nr) for j in range(nx-1)]
    s.update(slope_edges=np.array(edges),slope_lengths=np.full(len(edges),2.),slope_frontier=np.zeros(n,int),slope_rim=np.zeros(n,int));s['rock'][:]=100.;s['soil'][:]=0.;s['immobile'][:]=0.;s['soil'][2]=10.
    f.update(repose_degrees=38.,repose_tolerance_m=.001,discharge=np.array([8.]),mineral_transfer_m_s=0.)
    r=_core.form_reach_landform(s,f,.0001,.0001,.05);assert r['gravity_transfer_m3']>0 and abs(r['gravel_residual'])<1e-8
    z=r['soil']+s['rock'];e=np.asarray(edges);assert np.max(abs(z[e[:,0]]-z[e[:,1]]))<=2*np.tan(np.radians(38.))+.00100001
