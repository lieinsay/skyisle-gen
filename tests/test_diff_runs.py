import json

import numpy as np

from docs.probes.diff_runs import diff_npz


def test_diff_npz_compares_scalar_json_before_string_width(tmp_path):
    before = tmp_path / "a.npz"
    after = tmp_path / "b.npz"
    np.savez(before, meta=json.dumps({"seconds": 1.2, "rows": 100}), island=np.array([1, 2], dtype=np.int16))
    np.savez(after, meta=json.dumps({"seconds": 10.71, "rows": 100}), island=np.array([1, 2], dtype=np.int16))
    assert diff_npz(before, after, "lod.npz", 0) == []

    np.savez(after, meta=json.dumps({"seconds": 10.71, "rows": 101}), island=np.array([2, 1], dtype=np.int16))
    assert diff_npz(before, after, "lod.npz", 0) == ["lod.npz:meta JSON 不同", "lod.npz:island 差 2 / 2 个"]
