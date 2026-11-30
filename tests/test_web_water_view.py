import numpy as np
import pytest
import hashlib
import json
import threading
from pathlib import Path

from skyisle_gen.web.water_view import WaterViews, flow_tracer, write_cell_readings
from skyisle_gen.web.water_source import matches_manifest


def test_cell_probe_and_traces_use_the_signed_exchange_of_the_same_frame(tmp_path):
    # 两个上游格从相反的边方向流入格 1，再从岛缘排出；干边没有通量。
    faces = np.array([[0, 1, 0, 1], [1, 2, 1, 2], [1, -1, 2, 3], [1, 3, 3, 4]])
    xyz = np.array([[0, 0, 0], [1, 2, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]], float)
    topology = dict(faces=faces, xyz=xyz, cell_count=4)
    frame = dict(moment_flow=np.array([3., -5., 7., 0.]), moment_stage=np.ones(4),
                 moment_volume=np.array([2., 12., 4., 0.]))
    trace = flow_tracer(topology, frame)
    before, after = trace(1, True), trace(1, False)
    assert before["cells"] == [1, 2] and after["cells"] == [1]
    assert before["crossings"] == [[1.75, 1., 0., 1, -5.]]
    assert after["crossings"] == [[2.5, 1., 0., 2, 7.]]
    assert trace(3, True)["crossings"] == []
    token = "e"*32
    (tmp_path/token).mkdir()
    write_cell_readings(tmp_path/token/"cells.bin", faces, frame)
    views = WaterViews(tmp_path, cache=tmp_path)
    assert views.cell(token, 1) == dict(cell=1, volume_m3=12., inflow_m3s=8., outflow_m3s=7., incoming_faces=2)
    assert views.cell(token, 3)["incoming_faces"] == 0
    with pytest.raises(ValueError):
        views.cell(token, 4)


def test_preview_does_not_invalidate_a_registered_planet(tmp_path):
    p = tmp_path/"manifest.json"
    manifest = {"seed": 42, "stage_keys": {"s04_climate": "weather"}}
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    entry = {"manifest_sha256": "", "source_manifest_sha256": key}
    manifest["stage_keys"]["s10_output"] = "preview"
    p.write_text(json.dumps(manifest), "utf8")
    assert matches_manifest(p, entry)
    manifest["stage_keys"]["s04_climate"] = "different"
    p.write_text(json.dumps(manifest), "utf8")
    assert not matches_manifest(p, entry)


def test_water_classes_preserve_the_native_shore_and_connected_lake(tmp_path):
    from test_local_watershed import fixture
    from test_flow_surface import stored
    from skyisle_gen.web.water_view import export_view
    import gzip
    terrain = np.full((7, 7), 110.)
    terrain[2:5, 2:5] = 100.
    mesh = fixture(2, height=terrain)
    state, topo = mesh.state(), mesh.view_mesh()
    head = np.maximum(104., mesh.dry_levels())
    volume = stored(state, head[topo["triangles"][:, 3]])
    flux = np.zeros(len(topo["faces"]))
    cfg = {"num": {"hydro.stream_min_km2": .02}, "vec": {}}
    frame = dict(moment_stage=head, moment_volume=volume, moment_flow=flux)
    export_view(tmp_path, {"island": 0}, lambda report: (mesh, frame, [], "test", cfg), lambda msg: None)
    scene = json.loads((tmp_path/"scene.json").read_bytes())
    assert scene["lake_count"] + scene["small_basin_count"] == 1
    body = np.fromfile(tmp_path/"bodies.bin", "<f8")
    assert body[2] == pytest.approx(volume.sum())
    corners = np.frombuffer(gzip.decompress((tmp_path/"surface.gz").read_bytes()), "<u4").reshape(-1,3,3)
    depths = corners[:,:,1].view("<f4")
    xyz = topo["xyz"]
    expected = head[corners[:,0,2],None] - xyz[corners[:,:,0],1]
    np.testing.assert_allclose(depths, expected, atol=1e-5)
    assert (depths < 0).any() and np.all((corners[:,1,2] & 7)==(2 if body[1]>=80000. else 4))
    assert np.all((corners[:,1,2] >> 4)==1)


def test_surveyed_channel_edges_exist_on_dry_land_without_publishing_water():
    from test_local_watershed import fixture
    mesh = fixture(2)
    cfg = {"num": {"hydro.stream_min_km2": .02}, "vec": {}}
    surveyed = mesh.water_view_surface(cfg, None, None, None)
    assert len(surveyed["channels"])>0 and not len(surveyed["depth"])
    edges = {tuple(sorted(e)) for e in mesh.state()["edges"]}
    assert all(tuple(sorted(e)) in edges for e in surveyed["channels"])


def test_spill_side_survives_float_display_at_a_nearly_level_outlet(tmp_path):
    import gzip
    from test_local_watershed import fixture
    from test_flow_surface import stored
    from skyisle_gen.web.water_view import export_view
    ground = np.full((7,7),1600.)
    ground[2:5,2:5] = 1200.
    ground[3,:3] = 1300.
    ground[2,2:4] = [1300.-1e-7,1300.+1e-7]
    mesh = fixture(1,height=ground)
    topo = mesh.view_mesh()
    head = np.maximum(1305.,mesh.dry_levels())
    volume = stored(mesh.state(),head[topo["triangles"][:,3]])
    frame = dict(moment_stage=head,moment_volume=volume,moment_flow=np.zeros(len(topo["faces"])))
    cfg = {"num":{"hydro.stream_min_km2":.02},"vec":{}}
    export_view(tmp_path,{"island":0},lambda _: (mesh,frame,[],"test",cfg),lambda _: None)
    scene=json.loads((tmp_path/"scene.json").read_bytes())
    wire=gzip.decompress((tmp_path/"surface.gz").read_bytes())
    n=scene["water_vertices"]
    corners=np.frombuffer(wire,"<u4",count=3*n).reshape(-1,3,3)
    shore=np.frombuffer(wire,"<f4",offset=12*n).reshape(-1,3)
    mixed=corners[:,2,2]!=0xffffffff
    bed=topo["xyz"][corners[mixed,:,0],1]
    spill=np.fromfile(tmp_path/"bodies.bin","<f8").reshape(-1,5)[(corners[mixed,1,2]>>4)-1,3,None]
    expected=(spill-bed).astype("<f4")
    assert np.any((expected!=0)&(np.abs(expected)<1e-6))
    assert len(shore)==scene["split_shores"]==mixed.sum()
    np.testing.assert_array_equal(shore[corners[mixed,2,2]],expected)


@pytest.mark.parametrize("facets", [0, 1])
def test_entire_catchment_follows_its_outlet_even_when_dry(facets):
    from test_local_watershed import fixture
    from test_flow_surface import stored
    mesh = fixture(2)
    state = mesh.state()
    cfg = {"num": {"hydro.stream_min_km2": .02, "local.facet_flow": facets}, "vec": {}}
    rec = (mesh.facet_routing() if facets else mesh.routing())["receiver"]
    survey = mesh.water_view_surface(cfg, None, None, None)
    ids, regions = survey["vertex_catchment"], survey["catchments"]
    assert np.array_equal(ids[rec>=0], ids[rec[rec>=0]])
    assert set(r["outlet_node"] for r in regions) == set(np.flatnonzero(rec<0))
    assert np.array_equal(ids[[r["outlet_node"] for r in regions]], np.arange(1, len(regions)+1))
    areas = np.array([r["area_m2"] for r in regions])
    ranks = np.array([r["channel_rank"] for r in regions])
    assert 0 in ranks and all(r["number"]==0 and r["flowing_edges"] is None for r in regions)
    np.testing.assert_array_equal(np.flatnonzero(ranks)+1,np.unique(ids[survey["channels"][:,0]]))
    np.testing.assert_array_equal(ranks[ranks>0],np.arange(1,np.count_nonzero(ranks)+1))
    assert all(not r["major_scale"] or r["stream_order"]>=3 for r in regions)
    assert np.all(areas[:-1]>=areas[1:]) and ids.min()==1
    np.testing.assert_allclose(areas, np.bincount(ids, state["nodes"][:,6])[1:])
    assert all(r["wet_area_m2"] is None for r in regions)
    ground = state["nodes"][:,2:4].sum(1)
    faces = state["triangles"]
    for level in (ground.min()-1, ground.mean(), ground.max()+1):
        heads = np.maximum(level,mesh.dry_levels())
        volume = stored(state, heads[faces[:,3]])
        wet = mesh.water_view_surface(cfg,heads,volume,np.zeros(len(state["faces"])))
        np.testing.assert_array_equal(wet["vertex_catchment"],ids)
        assert [r["outlet_node"] for r in wet["catchments"]] == [r["outlet_node"] for r in regions]
        np.testing.assert_array_equal([r["channel_rank"] for r in wet["catchments"]],ranks)
        assert [(r["major_scale"],r["stream_order"],r["longest_channel_m"]) for r in wet["catchments"]] == [
            (r["major_scale"],r["stream_order"],r["longest_channel_m"]) for r in regions]
        assert all(r["number"]==0 and r["flowing_edges"]==0 for r in wet["catchments"])  # 有静水也不足以证明成河
        parts = np.array([r["wet_area_m2"] for r in wet["catchments"]])
        # 独立积分：水平抬高水头时，库存对水头的导数等于实际湿面积。
        h=heads[faces[:,3]]
        delta=1e-5
        expected=(stored(state,h+delta).sum()-stored(state,h-delta).sum())/(2*delta)
        np.testing.assert_allclose(parts.sum(),expected,rtol=1e-7,atol=.1)
        assert np.all(parts>=0) and np.all(parts<=areas+1e-7)
        if level>ground.max(): np.testing.assert_allclose(parts,areas)


def test_preparing_a_day_deduplicates_and_retries_a_failed_job(tmp_path, monkeypatch):
    from skyisle_gen.web import water_view
    from types import SimpleNamespace
    rid = tmp_path/"planet"
    rid.mkdir()
    for name in ("manifest.json", "config.resolved.toml"):
        (rid/name).touch()
    monkeypatch.setattr(water_view, "_ctx_from_run", lambda path: SimpleNamespace(
        out_dir=Path(path), seed=42, load_json=lambda *_: {"calendar": {"year_days_solar":336}}))
    monkeypatch.setattr(water_view, "registered_source", lambda *args: ([], None))
    started, proceed = threading.Event(), threading.Event()
    calls = []
    def export(product, selection, source, report):
        calls.append(selection["day"])
        report("回放中")
        started.set()
        assert proceed.wait(5)
        if len(calls)==1:
            raise ValueError("天气不匹配")
        (product/"scene.json").write_text("{}", "utf8")
    monkeypatch.setattr(water_view, "export_view", export)
    views = WaterViews(tmp_path)
    query = dict(run="planet", node=0, island=0, day=86)
    token = views.prepare(query)
    worker = views.worker
    assert started.wait(5)
    assert views.prepare(query)==token and views.status(token)["message"]=="回放中"
    proceed.set()
    worker.join(5)
    assert views.status(token)["message"]=="天气不匹配"
    assert views.prepare(query)==token
    worker = views.worker
    if worker:
        worker.join(5)
    assert views.status(token).is_file() and views.prepare(query)==token and calls==[86,86]
