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
