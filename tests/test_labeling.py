# Small fake paths to check the labeling rules, one per pattern of the task sheet.

import pandas as pd

from src.labeling import (build_segments, comes_back, count_bad_segments, dedup_per_second, label_all,
                          labels_to_records, near_cell_change, residual_jumps)

KM_LAT = 1 / 111.2  # degrees latitude per km
BASE_LAT, BASE_LON = 58.0, 25.0
T0 = pd.Timestamp("2026-10-19 12:00", tz="UTC")

# Cells: name -> (eci, km north, km east, radius m)
CELLS = {
    "A": (1, 0, 0, 500),
    "A2": (2, 0.3, 0, 500),  # almost the same place as A
    "B": (10, 20, 0, 500),
    "B1": (11, 20, 0, 500),
    "B2": (12, 20.4, 0, 500),
    "B3": (13, 20.8, 0, 500),
    "C": (20, 0, 5, 500),  # further along the road, beyond A's error radius
    "S": (30, 0, -20, 500),  # sideways jump target
    "S2": (31, 0.4, -20, 500),  # wrong location close to S
    "Aold": (3, 0, 0, 500),  # another cell on the same mast as A
    "Z": (50, 100, 0, 500),  # 100 km away
    "Z2": (51, 100.3, 0, 500),  # next to Z
    "Y": (60, 500, 0, 500),  # 500 km away
    "Y2": (61, 500.3, 0, 500),  # next to Y
    "G1": (70, 0, 0, 20000),  # three big cells that overlap
    "G2": (71, 15, 0, 20000),
    "G3": (72, 0, 15, 20000),
}


def make(seq, dt_s=1.0, times=None, device=1):
    # records from a list of cell names
    rows = []
    for i, name in enumerate(seq):
        eci, n_km, e_km, r = CELLS[name]
        t = T0 + pd.Timedelta(seconds=times[i] if times else i * dt_s)
        rows.append(
            dict(step=i + 1, eci_nci=eci, ts=t, outer_radius=r,
                 pt_lat=BASE_LAT + n_km * KM_LAT,
                 pt_lon=BASE_LON + e_km * KM_LAT / 0.53)  # cos(58 deg) ~ 0.53
        )
    df = pd.DataFrame(rows)
    df.insert(0, "device", device)
    return df


def bad_idx(seq, dt_s=1.0, times=None):
    # label the path and return the positions of the bad records
    df = make(seq, dt_s, times)
    rec = labels_to_records(df, label_all(build_segments(df)))
    bad = [i for i in range(len(rec)) if rec["label_bad"][i] == 1]
    return bad, rec


def test_ping_pong():  # 1. A-B-A
    bad, rec = bad_idx(["A", "A", "B", "A", "A"])
    assert bad == [2]
    assert rec.loc[2, "pattern"] == "ping_pong"


def test_sequential_ping_pong():  # 2. A-B-A-B-A
    bad, _ = bad_idx(["A", "A", "B", "A", "B", "A", "A"])
    assert bad == [2, 4]


def test_duplicates_in_b():  # 3. A-B-B-B-B-A
    bad, _ = bad_idx(["A", "B", "B", "B", "B", "A"])
    assert bad == [1, 2, 3, 4]


def test_several_wrong_close_locations():  # 4. A-B1-B2-..-Bn-A
    bad, rec = bad_idx(["A", "B1", "B2", "B3", "A"])
    assert bad == [1, 2, 3]
    assert set(rec.loc[bad, "pattern"]) == {"excursion"}


def test_return_to_almost_same_location():  # 5. A1-B-A2
    bad, _ = bad_idx(["A", "B", "A2"])
    assert bad == [1]


def test_duplicates_in_a():  # 6. A-A-A-B-A-A-A
    bad, _ = bad_idx(["A", "A", "A", "B", "A", "A", "A"])
    assert bad == [3]


def test_isolated_sideways_jump():  # 7. A-B-C
    bad, rec = bad_idx(["A", "S", "C"], dt_s=60)
    assert bad == [1]
    assert rec.loc[1, "pattern"] == "sideways"


def test_sideways_jump_several_locations():  # 8. A-B1-B2-C
    bad, _ = bad_idx(["A", "S", "S2", "C"], dt_s=30)
    assert bad == [1, 2]


def test_real_fast_travel_is_kept():
    # 20 km every 10 minutes = 120 km/h, A -> B -> further on
    CELLS["F"] = (40, 40, 0, 500)
    bad, _ = bad_idx(["A", "B", "F"], dt_s=600)
    assert bad == []


def test_slow_round_trip_is_kept():
    # A -> B (20 km) -> A with 30 min in between each: plausible by car
    bad, _ = bad_idx(["A", "B", "A"], times=[0, 1800, 3600])
    assert bad == []


def test_handover_flicker_labels_the_flicker_back():
    # Phone really moves A -> B (20 km in 10 min); the A in between flickers back.
    bad, rec = bad_idx(["A", "A", "B", "A", "B", "B", "B"], times=[0, 1, 600, 601, 602, 603, 604])
    assert bad == [3]
    assert rec.loc[3, "pattern"] == "flicker"


def test_no_flicker_when_the_phone_goes_back_to_a():
    # A and a far cell B take turns in the same minute, then the phone is at A again.
    # The B's are the wrong records, not the A's (phone 6606, steps 23820-23838).
    seq = ["A", "B", "A", "A2", "B", "A", "B", "A"]
    times = [0, 1, 2, 3, 60, 61, 62, 300]
    bad, rec = bad_idx(seq, times=times)
    assert bad == [1, 4, 6]
    assert "flicker" not in set(rec["pattern"])


def test_small_jumps_within_cell_radius_are_normal():
    bad, _ = bad_idx(["A", "A2", "A", "A2", "A"])
    assert bad == []


def test_stale_cell_is_labeled_off_path():
    # The old cell keeps reporting for an hour, then the phone shows up 100 km
    # away 2 minutes later and stays there. A -> Z directly is ~95 km/h, Aold -> Z is not possible.
    seq = ["A", "A", "Aold", "Aold", "Aold"] + ["Z", "Z2"] * 3
    times = [0, 1, 2, 1800, 3600] + [3720 + i for i in range(6)]
    bad, rec = bad_idx(seq, times=times)
    assert bad == [2, 3, 4]
    assert set(rec.loc[bad, "pattern"]) == {"off_path"}


def test_long_stay_before_a_one_way_jump_is_kept():
    # 40 records in A over 40 minutes, then the phone is 100 km away 1 s later and stays there. Both sides can
    # be right (the phone may have left A before the network noticed), so pass 2 must not drop the long stay.
    seq = ["A2", "A"] + ["Aold"] * 40 + ["Z", "Z2"] * 10
    times = [0, 1] + [2 + 60 * i for i in range(40)] + [2342 + i for i in range(20)]
    bad, rec = bad_idx(seq, times=times)
    assert bad == []


def test_cell_coming_back():
    # B comes back after 5 minutes with A (far away) in between: B is stuck there, so it counts like 1 segment
    seg = build_segments(make(["B", "A", "B", "C"], times=[0, 100, 400, 401]))
    assert comes_back(seg).tolist() == [True, False, True, False]
    seg = build_segments(make(["B", "A", "B"], times=[0, 30, 60]))  # back within 2 minutes: a flicker, not stuck
    assert not comes_back(seg).any()


def test_one_way_jump_after_a_gap_is_kept():
    # 25 hops around A, half an hour without data, then 25 hops 500 km away.
    # Nobody comes back, so neither side is labeled; the jump is only reported.
    seq = ["A", "A2"] * 13 + ["Y", "Y2"] * 13
    times = list(range(26)) + [1800 + i for i in range(26)]
    df = make(seq, times=times)
    seg = label_all(build_segments(df))
    assert not seg["bad"].any()
    jumps = residual_jumps(seg)
    assert len(jumps) == 1
    assert jumps["dist_km"].iat[0] > 400


def test_short_detour_is_dropped():
    # Two segments 500 km away in the middle of 50 around A: cheaper to drop than to keep.
    seq = ["A", "A2"] * 13 + ["Y", "Y2"] + ["A", "A2"] * 13
    times = [i * 3000 for i in range(len(seq))]  # too slow for the pattern rules
    bad, rec = bad_idx(seq, times=times)
    assert bad == [26, 27]
    assert set(rec.loc[bad, "pattern"]) == {"off_path"}


def test_wild_hopping_inside_big_cells_is_normal():
    # 15-21 km hops in the same second, but the cells are 20 km big and overlap.
    bad, _ = bad_idx(["G1", "G2", "G3", "G1", "G3", "G2", "G1", "G2", "G1"], dt_s=0.001)
    assert bad == []


def test_devices_are_labeled_separately():
    one = make(["A", "A", "B", "A", "A"], device=1)
    two = make(["A", "A", "A", "B", "A"], device=2)
    df = pd.concat([one, two], ignore_index=True)
    seg = label_all(build_segments(df))
    rec = labels_to_records(df, seg)
    assert len(seg) == 6  # the last A of device 1 and the first A of device 2 stay apart
    assert seg["device"].tolist() == [1, 1, 1, 2, 2, 2]
    assert [i for i, b in enumerate(rec["label_bad"]) if b] == [2, 8]


def test_dedup_keeps_first_record_per_second():
    times = ["2026-10-19 00:00:00.1", "2026-10-19 00:00:00.9", "2026-10-19 00:00:01.2", "2026-10-19 00:00:00.5"]
    df = pd.DataFrame({"device": [1, 1, 1, 2], "step": [1, 2, 3, 1], "ts": pd.to_datetime(times, utc=True),
                       "label_bad": [1, 0, 0, 0]})
    out = dedup_per_second(df)
    assert list(zip(out["device"], out["step"])) == [(1, 1), (1, 3), (2, 1)]  # the bad first record is kept too


def test_near_cell_change():
    df = make(["A", "A", "B", "C", "S", "S"], device=1)
    df["celltype_name"] = ["Macro", "Macro", "Micro", "Macro", "Macro", "Macro"]
    df["indoor"] = ["outdoor"] * 4 + ["indoor"] * 2
    two = make(["Z", "Z2"], device=2)
    two["celltype_name"] = [None, None]
    two["indoor"] = ["outdoor", "outdoor"]
    df = pd.concat([df, two], ignore_index=True)
    build_segments(df)  # adds segment_id
    # A-B and B-C are Macro <-> Micro, C-S is outdoor -> indoor. Device 2 has no change inside it,
    # and the step from device 1 to device 2 does not count.
    assert near_cell_change(df).tolist() == [True, True, True, True, True, True, False, False]


def test_count_bad_segments_after_a_filter():
    # two ping-pongs. Removing the first B leaves one wrong movement
    df = make(["A", "A", "B", "A", "A", "B", "A"])
    assert count_bad_segments(df) == 2
    assert count_bad_segments(df.drop(index=2)) == 1
