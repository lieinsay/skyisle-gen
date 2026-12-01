from pathlib import Path
import tomllib

import numpy as np
import pytest

from test_local_watershed import _core, fixture, flat_config


def through_basin(discharge, depth, grain_mm=2., feed=False):
    mesh = fixture(1)
    state = mesh.state()
    n = state['nodes']
    x, z = n[:, 0], n[:, 1]
    # A shallow throat in a valley with a fixed downstream rock lip.
    terrain = 120. - .015 * x + .1 * np.abs(z - 350.)
    k = int(np.argmin((x-350.)**2+(z-350.)**2))
    terrain[k] -= depth + 1.5
    n[:, 2] = terrain
    n[:, 3] = 0.
    n[k, 2] -= .4
    n[k, 3] = .4
    # A manufactured upstream delivery at the throat, expressed in the
    # native annual source units so the same routing used on an island sees Q.
    n[:, 7] = 0.
    route=_core.local_mesh_restore(state).routing()
    donors=np.flatnonzero(np.asarray(route['receiver'])==k)
    donor=donors[np.argmax(terrain[donors])]
    n[donor, 7] = discharge * (336.*86400.) * 1000. / n[donor, 6]
    if feed:
        n[donor, 2]-=.2
        n[donor, 3]=.2
    mesh = _core.local_mesh_restore(state)
    before = mesh.depression_at(k)
    assert before['spill_level_m']-before['bottom_m'] == pytest.approx(depth,abs=1e-6)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as f:
        config = tomllib.load(f)['island']
    config['surface'].update(window_yr=1.,dt_yr=1.,karst=False,k_ref=.0001 if feed else 0.,soil_p0_m_yr=0.,
                             weather_cdf=[0.]*5,creep_d_m2_yr=0.,slide_return_yr=0.)
    config['hydro']['reach_lith_grain_mm'] = [grain_mm]*5
    flat=flat_config(config)
    flat['num']['local.submerged_bedload']=1.
    flat['num']['local.record_final_bedload']=1.
    flat['num']['local.seconds_per_year']=336.*86400.
    ledger=mesh.evolve(_core.make_config(flat),42)
    after=mesh.state()['nodes']
    assert after[k,2]==n[k,2]
    if not feed:np.testing.assert_array_equal(after[:,2],n[:,2])
    assert abs(ledger['residual'])<1e-5 and ledger['max_local_fluvial_residual_m3']<1e-5
    return after[k,3],ledger['final_bed_solid_in_m3yr'][k],ledger['final_bed_solid_out_m3yr'][k]


def test_routed_discharge_alone_cannot_excavate_an_established_lake_floor():
    for flow in [0.,8.]:
        stock,arriving,leaving=through_basin(flow,.1)
        assert stock==pytest.approx(.4) and arriving==0. and leaving==0.


def test_sediment_entering_a_flooded_fan_settles_across_its_wet_bed():
    mesh = fixture(2, levels=np.full((6,6), 2, dtype=np.uint8))
    state = mesh.state()
    nodes = state['nodes']
    x, z = nodes[:, :2].T
    basin = (x>=300) & (x<=475) & (z>=275) & (z<=425)
    ground = 120. - .021*x + .026*np.abs(z-350.)
    ground[basin] = 106.
    nodes[:, 3] = np.where(x<300, .7, 0.)
    nodes[:, 2] = ground-nodes[:, 3]
    mesh = _core.local_mesh_restore(state)
    with (Path(__file__).resolve().parents[1]/'config/default.toml').open('rb') as f:
        config = tomllib.load(f)['island']
    config['surface'].update(window_yr=1., dt_yr=1., karst=False, k_ref=.0001, soil_p0_m_yr=0.,
                             weather_cdf=[0.]*5, creep_d_m2_yr=0., slide_return_yr=0.)
    flat = flat_config(config)
    flat['num'].update({'local.submerged_bedload':1., 'local.trace_direct_alluvium':1., 'local.record_final_bedload':1.})
    ledger = mesh.evolve(_core.make_config(flat), 42)
    arriving, leaving = ledger['final_bed_solid_in_m3yr'], ledger['final_bed_solid_out_m3yr']
    gained = ledger['direct_alluvium_m']
    assert np.any(gained[basin & (arriving==0)]>1e-9)
    transfer = ledger['final_lake_bed_transfer_m3yr']
    assert abs(transfer.sum())<1e-10
    solids = gained[basin]*nodes[basin,6]*(1.-config['surface']['porosity'])
    np.testing.assert_allclose(arriving[basin]-leaving[basin]+transfer[basin],solids,atol=1e-10)
    np.testing.assert_allclose(mesh.state()['nodes'][basin,2],nodes[basin,2],atol=1e-12,rtol=0.)


def test_throughflow_can_pass_arriving_gravel_while_a_deep_pool_retains_it():
    shallow,arriving,leaving=through_basin(8.,.1,feed=True)
    assert arriving>0 and 0<leaving<=arriving and shallow>=.4
    deep,arriving,leaving=through_basin(8.,20.,feed=True)
    assert deep>.4 and arriving>0 and leaving==pytest.approx(0.,abs=1e-10)
