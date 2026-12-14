# Rule-based labeling of unrealistic movements. LABEL.md explains the rules.
#
# Records in a row in the same cell are one segment. Pass 1 looks for
#     A  B1 .. Bn  C      (A = the last segment we trust)
# and labels the B's when they are far from A and C, A -> C is possible and
# the way through B is too fast. Pass 2 finds the best chain of segments
# twice (every segment counts 1, or counts with its records) and labels the
# segments that are on neither chain as off_path.

from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6371000

# the application filter from the task sheet: keep only these application names
APP_FILTER = ("EMM", "ESM", "S1-AP", "S1-AP-VOICE", "5GMM", "5GSM", "Nsmf", "NG-AP")

# the patterns of the task sheet (jump to B and back, or on to C). flicker and off_path are our own
SHEET_PATTERNS = ("ping_pong", "excursion", "sideways")

K = 2.0  # far = more than K * (r1 + r2) apart
SPEED_CAP_KMH = 200  # faster than this is not possible
MAX_N = 6  # max number of wrong segments (B1..Bn) in one jump
MAX_EXCURSION_S = 1800  # max time from leaving A to reaching C
FLICKER_WINDOW_S = 120  # max length of an A-B-A-B flicker
MIN_DT_S = 1.0  # smallest time difference we use
MIN_RADIUS_M = 1000  # every cell counts as at least this big (the 50 m cells look fake)
LOOKBACK = 60  # how many segments back pass 2 looks
BREAK_PENALTY = 20  # what an impossible step costs in pass 2
MAX_WEIGHT = 30  # in pass 2 a big segment counts up to this many records (more than 1 break, less than 2)
RETURN_SEGMENTS = 10  # how far pass 2 looks for the same cell coming back


def load_data(folder="data/raw"):
    # one CSV per device
    files = sorted(Path(folder).glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["ts"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
    df = df.sort_values(["device", "step"]).reset_index(drop=True)
    return df


def add_location_points(df):
    # pt_lat, pt_lon = the point we measure distances from.
    # CIRCLE: the centre. ARC: the centroid of the sector, which is
    # 2 R sin(a) / (3 a) away from the antenna (a = half of the opening angle).
    df = df.copy()
    start = df["start_angle"].to_numpy(dtype=float)
    width = (df["end_angle"].to_numpy(dtype=float) - start) % 360
    circle = df["geometry_type"].to_numpy() == "CIRCLE"
    width = np.where(circle, 360, width)
    half = np.radians(width / 2)
    radius = df["outer_radius"].to_numpy(dtype=float)
    offset = np.where(circle, 0, 2 * radius * np.sin(half) / (3 * half))
    bearing = np.radians(start + width / 2)

    # the point `offset` metres away from the antenna in direction `bearing`
    lat1 = np.radians(df["latitude"].to_numpy(dtype=float))
    lon1 = np.radians(df["longitude"].to_numpy(dtype=float))
    ang = offset / EARTH_RADIUS_M
    lat2 = np.arcsin(np.sin(lat1) * np.cos(ang) + np.cos(lat1) * np.sin(ang) * np.cos(bearing))
    lon2 = lon1 + np.arctan2(np.sin(bearing) * np.sin(ang) * np.cos(lat1), np.cos(ang) - np.sin(lat1) * np.sin(lat2))
    df["pt_lat"] = np.degrees(lat2)
    df["pt_lon"] = np.degrees(lon2)
    return df


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def build_segments(df):
    # one row per segment (records in a row in the same cell of one device)
    # also adds segment_id to df
    new_seg = (df["eci_nci"] != df["eci_nci"].shift()) | (df["device"] != df["device"].shift())
    df["segment_id"] = new_seg.cumsum() - 1
    seg = df.groupby("segment_id").agg(
        device=("device", "first"),
        cell=("eci_nci", "first"),
        lat=("pt_lat", "first"),
        lon=("pt_lon", "first"),
        radius=("outer_radius", "first"),
        t_start=("ts", "first"),
        t_end=("ts", "last"),
        step_start=("step", "first"),
        step_end=("step", "last"),
        n_records=("step", "size"),
    )
    return seg


# ---- distances and times between the segments of one device ----

def seg_arrays(seg):
    # numpy arrays are much faster than pandas inside the loops
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    g = {}
    g["lat"] = seg["lat"].to_numpy()
    g["lon"] = seg["lon"].to_numpy()
    g["r"] = np.maximum(seg["radius"].to_numpy(dtype=float), MIN_RADIUS_M)
    g["t0"] = (seg["t_start"] - epoch).dt.total_seconds().to_numpy()
    g["t1"] = (seg["t_end"] - epoch).dt.total_seconds().to_numpy()
    return g


def dist(g, i, j):
    return haversine_m(g["lat"][i], g["lon"][i], g["lat"][j], g["lon"][j])


def tol(g, i, j):
    return K * (g["r"][i] + g["r"][j])


def excess(g, i, j):
    # the distance that the measurement error does not explain
    return max(0.0, dist(g, i, j) - tol(g, i, j))


def far(g, i, j):
    return dist(g, i, j) > tol(g, i, j)


def dt(g, i, j):
    # time between leaving segment i and arriving in segment j
    return max(g["t0"][j] - g["t1"][i], MIN_DT_S)


def plausible(g, i, j):
    if not far(g, i, j):
        return True
    return excess(g, i, j) / dt(g, i, j) <= SPEED_CAP_KMH / 3.6


# ---- labeling ----

def find_flickers(g, kept, i, b0):
    # A (B A)+ B ...: the phone really moved to B and the A's in between flicker
    # back. Returns the positions (in kept) of those A's, or [].
    a = kept[i]
    sides = []
    next_pos = None  # the first segment after the A's and B's
    for pos in range(i + 1, len(kept)):
        s = kept[pos]
        if g["t0"][s] - g["t0"][b0] > FLICKER_WINDOW_S:
            next_pos = pos
            break
        if not far(g, a, s):
            sides.append((pos, "A"))
        elif not far(g, b0, s):
            sides.append((pos, "B"))
        else:
            next_pos = pos
            break
    if len(sides) < 3 or sides[-1][1] != "B":
        return []
    # the phone must stay at B. If it is back at A right after, the B's were the
    # wrong ones (often far records of the core network in the same second)
    if next_pos is not None and not far(g, a, kept[next_pos]):
        return []
    flick = []
    for pos, side in sides:
        if side == "A":
            flick.append(pos)
    return flick


def label_segments(seg):
    # pass 1 on one device, adds the columns bad and pattern
    g = seg_arrays(seg)
    bad = np.zeros(len(seg), dtype=bool)
    pattern = np.full(len(seg), "", dtype=object)

    kept = list(range(len(seg)))
    i = 0
    while i < len(kept) - 2:
        a = kept[i]
        hit = None
        for n in range(1, MAX_N + 1):
            if i + 1 + n >= len(kept):
                break
            bs = kept[i + 1 : i + 1 + n]
            c = kept[i + 1 + n]
            if g["t0"][c] - g["t1"][a] > MAX_EXCURSION_S:
                break
            if not far(g, a, bs[-1]):
                break  # the B's must stay away from A
            c_is_far = True
            for b in bs:
                if not far(g, b, c):
                    c_is_far = False
            if not c_is_far:
                continue  # C is not the return point yet, try a longer jump
            if not plausible(g, a, c):
                continue
            # A -> B or B -> C must be too fast
            speed = 0
            for b in bs:
                speed = max(speed, excess(g, a, b) / dt(g, a, b), excess(g, b, c) / dt(g, b, c))
            if speed > SPEED_CAP_KMH / 3.6:
                hit = (bs, c)
                break
        if hit is None:
            i += 1
            continue
        bs, c = hit
        returns = not far(g, a, c)

        if returns:
            flick = find_flickers(g, kept, i, bs[0])
            if flick:
                for pos in flick:
                    bad[kept[pos]] = True
                    pattern[kept[pos]] = "flicker"
                for pos in reversed(flick):
                    del kept[pos]
                i += 1
                continue

        if not returns:
            name = "sideways"
        elif len(bs) == 1:
            name = "ping_pong"
        else:
            name = "excursion"
        for b in bs:
            bad[b] = True
            pattern[b] = name
        del kept[i + 1 : i + 1 + len(bs)]
        # i stays: check A again with its new neighbours (A-B-A-B-A)

    out = seg.copy()
    out["bad"] = bad
    out["pattern"] = pattern
    return out


def comes_back(seg):
    # True for a segment whose cell comes back within RETURN_SEGMENTS segments, more than FLICKER_WINDOW_S
    # later, with a far segment in between (like a stuck cell between records of the real place).
    # Uses all segments, also the ones pass 1 labelled.
    g = seg_arrays(seg)
    cell = seg["cell"].to_numpy()
    back = np.zeros(len(seg), dtype=bool)
    for i in range(len(seg)):
        for j in range(i + 2, min(len(seg), i + RETURN_SEGMENTS + 1)):
            if cell[j] != cell[i] or g["t0"][j] - g["t1"][i] <= FLICKER_WINDOW_S:
                continue
            for k in range(i + 1, j):
                if far(g, i, k):
                    back[i] = back[j] = True
    return back


def best_chain(g, weight):
    # For every segment we look up to LOOKBACK segments back for the best chain it can continue.
    # A possible step adds the weight of the segment, an impossible step costs BREAK_PENALTY.
    # Returns True for the segments on the best chain.
    n = len(weight)
    score = weight.copy()
    prev = np.full(n, -1)
    for i in range(n):
        for j in range(max(0, i - LOOKBACK), i):
            s = score[j] + weight[i]
            if not plausible(g, j, i):
                s = s - BREAK_PENALTY
            if s > score[i]:
                score[i] = s
                prev[i] = j

    # walk back from the end of the best chain
    on_path = np.zeros(n, dtype=bool)
    i = int(score.argmax())
    while i != -1:
        on_path[i] = True
        i = prev[i]
    return on_path


def label_off_path(seg):
    # pass 2 on one device, after label_segments. Segments that are not on the best chain are off_path.
    # We find the chain twice: once every segment counts 1, once a segment counts with its records (up to
    # MAX_WEIGHT), so a long stay is not dropped for one jump at its end (a one-way jump). A segment whose
    # cell comes back between far records counts 1 there too. Only segments off both chains are labelled.
    kept = seg[~seg["bad"]]
    g = seg_arrays(kept)
    ones = np.ones(len(kept))
    records = np.minimum(kept["n_records"].to_numpy(), MAX_WEIGHT).astype(float)
    records[comes_back(seg)[~seg["bad"].to_numpy()]] = 1
    on_path = best_chain(g, ones) | best_chain(g, records)

    out = seg.copy()
    off = kept.index[~on_path]
    out.loc[off, "bad"] = True
    out.loc[off, "pattern"] = "off_path"
    return out


def label_all(seg):
    # both passes, device by device
    parts = []
    for device, s in seg.groupby("device", sort=False):
        s = label_segments(s)
        s = label_off_path(s)
        parts.append(s)
    return pd.concat(parts)


def labels_to_records(df, seg):
    # every record gets the label of its segment
    out = df.drop(columns=["label_bad", "pattern"], errors="ignore")
    out = out.join(seg[["bad", "pattern"]], on="segment_id")
    out = out.rename(columns={"bad": "label_bad"})
    out["label_bad"] = out["label_bad"].astype(int)
    return out


def residual_jumps(seg):
    # steps between kept segments that are still not possible (one-way jumps)
    rows = []
    for device, kept in seg[~seg["bad"]].groupby("device", sort=False):
        g = seg_arrays(kept)
        for i in range(len(kept) - 1):
            if not plausible(g, i, i + 1):
                rows.append({"device": device, "from_step": kept["step_end"].iat[i],
                             "to_step": kept["step_start"].iat[i + 1], "dist_km": dist(g, i, i + 1) / 1000})
    return pd.DataFrame(rows)


def run_labeling(folder="data/raw", keep_apps=None):
    # load and label, returns the records with label_bad and pattern.
    # keep_apps (for example APP_FILTER) drops the other application names
    # before labeling, because removing records changes the neighbours.
    df = load_data(folder)
    if keep_apps is not None:
        df = df[df["application_name"].isin(keep_apps)].reset_index(drop=True)
    df = add_location_points(df)
    seg = label_all(build_segments(df))
    return labels_to_records(df, seg)


def count_bad_segments(df, patterns=SHEET_PATTERNS):
    # label the records again and count the bad segments with one of `patterns`.
    # Used to see how many wrong movements are left after a filter removed some records.
    d = df.sort_values(["device", "step"]).reset_index(drop=True)
    d = d.drop(columns=["segment_id"], errors="ignore")
    seg = label_all(build_segments(d))
    return int(seg["pattern"].isin(patterns).sum())


def dedup_per_second(df):
    # keep the first record of every second per device (without looking at the label)
    d = df.copy()
    d["sec"] = d["ts"].dt.floor("s")
    d = d.sort_values(["device", "step"])
    d = d.drop_duplicates(["device", "sec"])
    return d.drop(columns="sec")


def near_cell_change(rec):
    # True for the records of a segment that starts or ends at a change between a Macro cell and
    # another cell type (or no cell type), or between indoor and outdoor, inside one device.
    # The task sheet says such movements can be noisy for other reasons. rec needs segment_id.
    first = rec.groupby("segment_id")[["device", "celltype_name", "indoor"]].first()
    kind = (first["celltype_name"] == "Macro").astype(str) + first["indoor"].astype(str)
    dev = first["device"]
    change_before = (kind != kind.shift()) & (dev == dev.shift())
    change_after = (kind != kind.shift(-1)) & (dev == dev.shift(-1))
    return rec["segment_id"].map(change_before | change_after).to_numpy()
