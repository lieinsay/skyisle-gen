from skyisle_gen.web.bundle import build_river_display


def test_tributary_uses_the_downstream_point_by_source_index():
    upstream = [12, 4, 2, 1, 3, 1.5, 0.3]
    junction = [11, 5, 8, 2, 40, 6, 1.4]
    downstream = [10, 5, 9, 2, 44, 7, 1.6]
    rivers = {
        "cols": ["row", "col", "w_channel_m", "level", "acc_km2", "w_mean_m", "q_mean"],
        "segments": [
            {"island": 1, "basin": 3, "down": -1, "join": -1, "pts": [junction, downstream]},
            {"island": 1, "basin": 3, "down": 0, "join": 0, "pts": [upstream]},
            {"island": 1, "basin": 3, "down": 0, "join": -1, "pts": [upstream]},
        ],
    }

    display = build_river_display(rivers)

    assert display["n_segments"] == 3
    assert "segments" not in display
    assert rivers["segments"][1]["pts"] == [upstream]
    assert display["lines"] == [
        {"island": 1, "basin": 3, "pts": [[11.5, 5.5, *junction[2:]], [10.5, 5.5, *downstream[2:]]]},
        {"island": 1, "basin": 3, "pts": [[12.5, 4.5, *upstream[2:]], [11.5, 5.5, *junction[2:]]]},
    ]


def test_older_river_products_use_their_existing_lines():
    legacy = {"lines": [{"island": 1, "pts": [[3.5, 4.5, 2, 0, 1]]}], "cols": ["row", "col"]}
    assert build_river_display(legacy) == legacy
    assert build_river_display({**legacy, "segments": [{}]}) == {**legacy, "n_segments": 1}
