"""Independent geometry, finite-material and mass-balance checks for local formation trials."""
from pathlib import Path
import tomllib

import numpy as np
import pytest

from test_local_watershed import _core, config, fixture, flat_config, forcing


def test_two_rock_reconstructions_cannot_create_unsupported_detail():
    state = fixture(2).state(); state['hydraulic'] = False; n = state['nodes']; original = n[:,2].copy()
    a = np.where(np.arange(len(n))%2, 2., -2.); b = np.where(np.arange(len(n))%3, a*.5, -a)
    m = _core.local_mesh_restore(state); info = m.common_early_rock(original+a, original+b)
    dz = m.state()['nodes'][:,2] - original
    assert info['changed_nodes'] > 0 and abs(dz @ n[:,6]) < 1e-6
    assert np.all(dz[a*b <= 0] == 0) and np.all(dz[n[:,12]>0] == 0)
    assert np.all(np.abs(dz) <= np.minimum(abs(a), abs(b))+1e-9)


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
    assert ledger['lateral_fines_m3']<=ledger['lateral_rock_m3']+ledger['lateral_loose_m3']
    assert abs(ledger['residual'])<1e-5 and np.all(after[:,2]>=base[:,5]-1e-9)
