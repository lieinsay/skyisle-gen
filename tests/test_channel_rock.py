"""Explicit material contract across the Python/C++ experiment boundary."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
core = pytest.importorskip("skyisle_gen._core")


def test_joint_data_is_not_invented_from_strata():
    layers = dict(t_cap=5., t_sed=30., t_gab=20., bed_lime=3., bed_marl=2., bed_phase=0., scale=2.)
    lower = core.channel_rock_source(89., 95., 100., 0., layers)
    assert lower["minimum_rock_z"] == pytest.approx(84.)
    assert lower["lith"] == 1
    assert not lower["homogeneous_bank"]  # Crosses an actual layer boundary.
    upper = core.channel_rock_source(95., 99., 100., 0., layers)
    assert upper["minimum_rock_z"] == pytest.approx(90.)
    assert upper["homogeneous_bank"]


def test_abrasion_bank_export_and_missing_joint_contract():
    rows, material = [], []
    for k in range(12):
        bed = 10-.02*k
        rows.append([20.*k, bed, bed, 5., bed+1., 2., 5., .005])
        material.append(dict(young_pa=5e10, tensile_pa=2e6, wear_coefficient=3.3e6,
                             minimum_rock_z=bed-5, max_top_width=100.,
                             bank_coarse_fraction=.5, bank_loose_depth=.1, relax_banks=True))
    result = core.evolve_rock_channel(rows, .035, .35, .00001, 10000., 100., material)
    assert result["status"] == "complete"
    assert result["missing_joints"] == len(rows)-2
    assert result["plucked_m3"] == 0
    assert result["abrasion_m3"] > 0
    assert result["bank_eroded_m3"] > 0
    assert result["bank_eroded_bulk_m3"] > result["bank_eroded_m3"]
    assert result["fines_export_m3"] == pytest.approx(
        result["abrasion_m3"]+.5*result["bank_eroded_m3"])
    assert abs(result["residual_m3"]) < 1e-8
    assert np.all(np.array(result["bed"]) >= result["rock"])
    with pytest.raises(ValueError, match="explicit materials"):
        core.evolve_rock_channel(rows, .035, .35, .00001, 10000., 100., [])
