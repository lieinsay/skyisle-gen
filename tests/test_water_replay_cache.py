import numpy as np
import pytest

from test_local_watershed import fixture, forcing, water_config
from skyisle_gen.web.water_calendar import analogue_result, history_signature
from skyisle_gen.web.water_replay import ReplayCache, replay, trajectory_key


def test_midnight_resume_matches_native_and_ignores_unrelated_observations(tmp_path):
    mesh, cfg = fixture(1),water_config()
    cells = mesh.view_mesh()["cell_count"]
    w = dict(forcing(11),finite_pipes=[],end_at_moment=True,moment_day=9,moment_seconds=27000.)
    original = mesh.water(w,cfg,[],max_step_seconds=10800.)
    cache = ReplayCache(tmp_path);key="a"*64
    for _ in range(2):
        answer = replay(mesh,cfg,w,10800.,cache,key,cells,lambda _:None)
        for name in ("moment_stage","moment_low","moment_flow","moment_volume"):
            np.testing.assert_array_equal(answer[name],original[name])
    d,s,state = cache.find(key,(0,0.),(9,0.),cells,[])
    assert (d,s)==(9,0.)
    cache.save(key,9,7200.,state)
    assert cache.find(key,(0,0.),(9,7200.),cells,[])[:2]==(9,7200.)
    assert cache.find(key,(0,0.),(9,9000.),cells,[])[:2]==(9,0.)
    assert cache.find(key,(9,1.),(10,0.),cells,[]) is None
    assert cache.find("b"*64,(0,0.),(9,0.),cells,[]) is None
    cache._path(key,9,0.).write_bytes(b"broken")
    assert cache.find(key,(0,0.),(9,0.),cells,[])[:2]==(7,0.)
    unrelated=tmp_path/"keep.npz";unrelated.write_bytes(b"unrelated")
    small=ReplayCache(tmp_path,max_bytes=cache._path(key,7,0.).stat().st_size+512)
    small.save(key,10,0.,state)
    assert unrelated.read_bytes()==b"unrelated"
    assert sum(p.stat().st_size for p in tmp_path.glob(key+"*.npz"))<=small.max_bytes


def test_restart_is_bound_to_sources_and_start_clock(tmp_path):
    for name in ("bed-1.bin","weather.bin","state-1.bin","kernel"):
        (tmp_path/name).write_bytes(name.encode())
    def key(day=0):return trajectory_key(tmp_path,6068,1,"settings",tmp_path/"kernel",day,0.)
    first=key()
    assert first!=key(85)
    (tmp_path/"weather.bin").write_bytes(b"changed")
    assert key()!=first


def test_analogue_reports_observation_and_bounds_at_new_year_and_end_of_year():
    response=np.arange(672,dtype=float)
    rows=[dict(day=d,response=history_signature(response,336+d).tolist(),surface_m3=100.*d) for d in (0,30)]
    index=dict(references=rows)
    match=analogue_result(index,response,336,0,0.)
    assert match["reference"]["day"]==0 and match["estimated_surface_m3"]==0 and not match["outside"]
    mid=analogue_result(index,response,336,15,.5)
    assert 0<mid["estimated_surface_m3"]<3000
    assert analogue_result(index,response,336,335,.99)["outside"]
