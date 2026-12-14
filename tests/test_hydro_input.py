"""Read-only integration gates for an actual ZIB1 v5 sample, plus portable CTest coverage."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import zlib

import pytest

from skyisle_gen import _core
from skyisle_gen.web.water_source import Archive, published_weather

D = 86400
SHA = "3cdf401fa9fcd039cbd3ec23219017596e6ed310"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "build/island-body-6068-phase6/game/groups/6068"


@pytest.fixture(scope="module")
def sample():
    group = Path(os.environ.get("SKYISLE_HYDRO_GROUP", DEFAULT))
    if not group.exists() and "SKYISLE_HYDRO_GROUP" not in os.environ:
        pytest.skip("set SKYISLE_HYDRO_GROUP to the sealed phase6 group")
    p = group / "watershed"
    z, w = (p/"island-1.zib").read_bytes(), (p/"weather.bin").read_bytes()
    src = _core.HydroSource(z, w, 42, 6068, 1, SHA, 85, 27000.)
    raw = src.build().encode()
    hydro = src.decode(raw)
    weather = published_weather(Archive(p/"weather.bin", b"ZWW1", 6068, SHA))
    return src, hydro, raw, weather, z, w


def test_identity_and_reproducibility(sample):
    src, hydro, raw, _, z, w = sample
    assert src.zib_sha256 == hashlib.sha256(z).hexdigest() == "14b9798f531bd9078e286e3ecc59e6a9d88f398931e6bdb224f9d145967d159e"
    assert src.weather_sha256 == hashlib.sha256(w).hexdigest() == "1a26da48d0162612608a4f1ecf93a77865b86d6f7dc9a0713b2ec7b331311d4f"
    assert struct.unpack_from("<4sIIIQqi", raw) == (b"ZHY1", 1, len(raw)-16, zlib.crc32(raw[16:]), 42, 6068, 1)
    assert raw[36:204].decode() == src.zib_sha256 + SHA + src.weather_sha256
    assert struct.unpack_from("<diiid", raw, 204) == (D, 336, 2016, 85, 27000.)
    assert raw == src.build().encode() == hydro.encode()
    for offset in (0, 4, 12, len(raw)-1):
        broken = bytearray(raw)
        broken[offset] ^= 1
        with pytest.raises(ValueError, match="ZHY1"):
            src.decode(bytes(broken))
    for bad in (raw[:-1], raw+b"x", b""):
        with pytest.raises(ValueError, match="ZHY1"):
            src.decode(bad)
    # A valid archive from a different configuration must fail at the boundary.
    with pytest.raises(ValueError, match="island_sha1"):
        _core.HydroSource(z, w, 42, 6068, 1, "f"*40, 85, 27000.)
    with pytest.raises(ValueError, match="identity"):
        _core.HydroSource(z, w, 42, 6068, 2, SHA, 85, 27000.)


def reseal(data):
    struct.pack_into("<II", data, 8, len(data)-16, zlib.crc32(data[16:]))
    return bytes(data)


def test_semantic_errors_with_valid_crc(sample):
    src, _, raw, *_ = sample
    days, grid, links, start = (raw.index(tag) for tag in (b"DAYS", b"GRID", b"LINK", b"INIT"))
    c = grid+48
    first = raw[c:c+4]
    mutations = [(16, "Q", 41), (24, "q", 7), (32, "i", 2), (36, "c", b"a"),
                 (100, "c", b"a"), (140, "c", b"a"), (204, "d", 2400.), (212, "i", 365),
                 (216, "I", 336), (220, "i", 0), (224, "d", math.nan),
                 (raw.index(b"PARM")+4, "d", 0.), (days+8, "d", -1.), (days+16, "d", math.inf),
                 (days+24, "d", -1.), (grid+44, "I", 0xffffffff), (c+30, "4s", first),
                 (c+4, "i", 999999), (c+12, "f", -2.), (c+16, "f", math.nan),
                 (c+24, "f", 1.5), (c+28, "B", 255), (links+16, "i", -1),
                 (links+8+52, "d", 0.), (start+4, "d", -1.), (start+12, "d", -1.),
                 (start+20, "d", -1.), (start+28, "d", -1.), (len(raw)-8, "d", -1.)]
    for offset, fmt, value in mutations:
        bad = bytearray(raw)
        struct.pack_into("<"+fmt, bad, offset, value)
        with pytest.raises(ValueError, match="ZHY1: .+"):
            src.decode(reseal(bad))
    for bad in (raw[:days]+raw[grid:], raw[:links]+raw[start:], raw[:start], raw+b"x"):
        with pytest.raises(ValueError, match="ZHY1: .+"):
            src.decode(reseal(bytearray(bad)))
    print("rejected with repaired CRC", len(mutations)+4)


def test_weather_and_interval_conservation(sample):
    _, h, _, w, *_ = sample
    rates = h.summary()["rates"]
    daily = [h.integrate(i*D, (i+1)*D) for i in range(2016)]
    diff = []
    for p, (a, m, b), q in zip(w["rain_mm"], rates, daily, strict=True):
        diff.append(abs(q.rain_mm-p))
        assert min(a, m, b) >= 0 and abs((a+2*m+b)/4-p) < 1e-10
        if not p:
            assert a == m == b == q.rain_mm == 0
    assert max(diff) <= .001
    err = h.integrate(0., 2016*D).rain_mm-math.fsum(w["rain_mm"])
    assert abs(err) < 1e-9
    print("day max / six years mm", max(diff), err)
    assert daily[40].melt_mm > 0 and daily[72].rain_mm == 0 and daily[177].rain_mm > 0
    for day in (40, 72, 85, 177):
        t0, t1 = day*D+3587.125, (day+1)*D+73.875
        full = h.integrate(t0, t1)
        for dt in (1, 37, 600, 3600):
            parts = (h.integrate(t, min(t1, t+dt)).supply_m3
                     for t in (t0+i*dt for i in range(math.ceil((t1-t0)/dt))))
            assert math.isclose(math.fsum(parts), full.supply_m3, rel_tol=1e-10)
    for a, b in [(-1, 0), (2, 1), (0, math.inf), (0, 2016*D+1), (math.nan, 1)]:
        with pytest.raises(ValueError):
            h.integrate(a, b)


def test_grid_and_paired_transfers(sample):
    _, h, raw, _, z, _ = sample
    info = h.summary()
    body, _ = _core.IslandBody3D.deserialize_zib1(z)
    assert body.serialize_zib1(True) == z
    n = info["cells"]
    start = raw.index(b"GRID")+48
    cells = list(struct.iter_unpack("<IiiffffBB", raw[start:start+30*n]))
    assert len(set(c[0] for c in cells)) == n
    assert sum(c[3] for c in cells) == info["land_m2"]+info["lake_m2"]
    assert all(c[3] == body.spacing_m**2 and 0 <= c[1] <= 106 for c in cells)
    a, b = 85*D+27000., 85*D+35400.
    whole = h.integrate(a, b).supply_m3
    assert math.isclose(math.fsum(h.integrate_cell(i, a, b).supply_m3 for i in range(n)), whole, rel_tol=1e-12)
    assert math.isclose(math.fsum(h.integrate_catchment(i, a, b).supply_m3 for i in range(107)), whole, rel_tol=1e-12)
    state = h.moment(85, 27000.)
    reaches = body.summary()["reaches"]
    assert len(info["links"]) == len(state["transfer_m3s"]) == 123
    pairs = []
    for (u, i, v, j, cave, ratio), q in zip(info["links"], state["transfer_m3s"], strict=True):
        assert q >= 0 and 0 < ratio <= 1
        if cave >= 0:
            assert u == v and i < j
            assert (i, j, cave) == tuple(reaches[u][f] for f in ("sink_station", "spring_station", "into_cavity"))
            pairs.append(cave)
        elif u >= 76:
            assert reaches[v]["from_lake"] == u-76
        elif v >= 76:
            assert reaches[u]["into_lake"] == v-76
        else:
            assert reaches[u]["down_reach"] == v and reaches[u]["down_station"] == j
    assert len(set(pairs)) == len(pairs) == 36


def test_annual_integrated_balance(sample):
    _, h, *_ = sample
    for year in range(6):
        ledger = h.year_budget(year)
        total = h.integrate(year*336*D, (year+1)*336*D)
        assert abs(total.rain_m3-math.fsum(ledger.values())) < 1.e-10*total.rain_m3
        supplied = math.fsum(ledger[k] for k in ("river_m3", "rim_m3", "unlinked_spill_m3",
                                               "lake_loss_m3", "lake_storage_change_m3"))
        assert abs(supplied-total.supply_m3) < 1.e-10*total.supply_m3
    with pytest.raises(ValueError):
        h.year_budget(6)


def test_annual_outlets_and_stores(sample):
    src, h, *_ = sample
    old, new = [], []
    for d, seconds in [(i, 27000.) for i in range(336)] + [(85, 35400.)]:
        x, y = src.baseline(d, seconds), h.moment(d, seconds)
        if seconds == 27000.:
            old.append(x.total_outflow_m3s)
            new.append(y["river_out_m3s"])
        assert len(x.lake_volume_m3) == len(y["lake_volume_m3"]) == len(y["lake_stage_m"]) == 30
        assert min(y["lake_volume_m3"] + y["transfer_m3s"] + [y["fast_mm"], y["slow_mm"], y["snow_mm"]]) >= 0
        assert abs(y["runoff_m3s"] + y["lake_rain_m3s"] - y["lake_loss_m3s"] - y["lake_change_m3s"]
                   - y["river_out_m3s"] - y["rim_out_m3s"] - y["unlinked_spill_m3s"]) < 1.e-9
    assert old.index(max(old)) == 178
    assert math.isclose(math.fsum(old)/336, 12.837169506423212, abs_tol=1.e-9)
    print("phase6 / hydro1 07:30 mean", math.fsum(old)/336, math.fsum(new)/336)
    report = ROOT / "build/island-body-6068-hydro1/hydro_audit.json"
    if report.is_file():
        row = json.loads(report.read_bytes())["samples"]["year0_mean_0730"]
        assert math.isclose(row["hydro1"]["river_out_m3s"], math.fsum(new)/336, rel_tol=1.e-12)
