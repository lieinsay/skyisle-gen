from copy import deepcopy

import pytest

from skyisle_gen import island
from skyisle_gen.island import engine
from skyisle_gen.pipeline import Context


def test_generate_overrides_apply_to_one_request(tmp_path, monkeypatch):
    ctx = Context({"island": {"hydro": {"reach_geometry_v1": False}}, "engine": {"threads": 3}}, 42, tmp_path)
    initial = deepcopy(ctx.cfg)
    source = {
        "area_km2": 500, "main_area_km2": 450, "height_m": 600, "arable_frac": 0.1,
        "has_river": True, "age": 0.4, "precip": 0.4, "season_range": 15,
    }
    monkeypatch.setattr(island, "_node_inputs", lambda *args: source)

    def compute(request_ctx, node, config, inputs, **kwargs):
        return {"json": {"meta": {}}, "timing": {}, "threads": engine.threads(request_ctx)}

    monkeypatch.setattr(engine, "generate_cpp", compute)
    changed = island.generate(ctx, 6068, sets=["island.hydro.reach_geometry_v1=true", "engine.threads=1"], write=False)
    normal = island.generate(ctx, 6068, write=False)

    assert changed["island_config"]["hydro"]["reach_geometry_v1"] is True
    assert changed["threads"] == 1
    assert normal["island_config"]["hydro"]["reach_geometry_v1"] is False
    assert normal["threads"] == 3
    assert ctx.cfg == initial


def test_invalid_override_keeps_the_explicit_context_intact(tmp_path):
    ctx = Context({"island": {"extra": {"enabled": False}}, "engine": {"threads": 3}}, 42, tmp_path)
    initial = deepcopy(ctx.cfg)
    with pytest.raises(ValueError, match="不是表"):
        island.island_config(ctx, ["island.extra.enabled=true", "engine.threads.invalid=1"])
    assert ctx.cfg == initial
    assert not hasattr(ctx, "island_stamp")
