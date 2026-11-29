import numpy as np
import pytest

from skyisle_gen.web.water_view import WaterViews, flow_tracer, write_cell_readings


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
