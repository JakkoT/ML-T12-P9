# Finding bad records when only one time partition of the data can be sorted.
#
# The labelling rules (src/labeling.py) only make the labels. The prediction comes from a model alone.
# Every device is cut into partitions of `seconds`. Inside one partition we may sort the records, so we cut it into
# segments (records in a row in the same cell) and describe every segment by its neighbours in the same partition.
# Nothing from other partitions is used. The model is a random forest.

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src import labeling as L


def partition_features(df, seconds, offset=0):
    # one row of features per record (same order as df), NaN where a neighbour is missing.
    # Also returns the segment of every record, to weight the segments in training.
    d = df[["device", "step", "eci_nci", "ts", "pt_lat", "pt_lon", "outer_radius"]].copy()
    d["row"] = np.arange(len(d))
    d["part"] = (d["ts"] - pd.Timedelta(seconds=offset)).dt.floor(f"{seconds}s")
    d = d.sort_values(["device", "part", "step"]).reset_index(drop=True)
    d["device"] = d.groupby(["device", "part"], sort=False).ngroup()  # every partition is its own "device"

    seg = L.build_segments(d)
    seg["r"] = np.maximum(seg["radius"].astype(float), L.MIN_RADIUS_M)
    prev = seg.shift(1)
    after = seg.shift(-1)
    has_prev = prev["device"] == seg["device"]  # the segment before is in the same partition
    has_next = after["device"] == seg["device"]

    f = pd.DataFrame(index=seg.index)
    f["has_prev"] = has_prev.astype(float)
    f["has_next"] = has_next.astype(float)
    # distance in units of the two radii
    f["far_prev"] = (L.haversine_m(seg["lat"], seg["lon"], prev["lat"], prev["lon"]) / (seg["r"] + prev["r"])).where(has_prev)
    f["far_next"] = (L.haversine_m(seg["lat"], seg["lon"], after["lat"], after["lon"]) / (seg["r"] + after["r"])).where(has_next)
    # small when the phone comes back to where it was before (A-B-A)
    back = L.haversine_m(prev["lat"], prev["lon"], after["lat"], after["lon"]) / (prev["r"] + after["r"])
    f["prev_next_close"] = back.where(has_prev & has_next)
    f["dt_prev"] = (seg["t_start"] - prev["t_end"]).dt.total_seconds().where(has_prev)
    f["dt_next"] = (after["t_start"] - seg["t_end"]).dt.total_seconds().where(has_next)
    f["n_records"] = seg["n_records"]
    f["duration"] = (seg["t_end"] - seg["t_start"]).dt.total_seconds()
    f["log_radius"] = np.log10(seg["r"])
    f["partition_segments"] = seg.groupby("device")["lat"].transform("size")
    f["position"] = seg.groupby("device").cumcount() / f["partition_segments"]

    out = d[["row", "segment_id"]].join(f, on="segment_id").sort_values("row").reset_index(drop=True)
    return out.drop(columns=["row", "segment_id"]), out["segment_id"]


def segment_weights(segment):
    # 1 / (rows of the segment), so every segment counts once and a long stuck cell does not count 100 times
    return 1 / segment.map(segment.value_counts()).to_numpy()


def make_model(min_leaf=300):
    # all features are >= 0, so -1 marks a missing neighbour. Big leaves (at least 300 rows) give smooth scores.
    return make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=min_leaf, max_features="sqrt",
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=0))
