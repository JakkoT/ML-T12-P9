# Checks for the partition features: they may only use the records of the same partition.

import numpy as np
import pandas as pd

from src.partitions import make_model, partition_features, segment_weights
from tests.test_labeling import make


def test_features_do_not_use_other_partitions():
    # two 60 s partitions. Removing the second one must not change the features of the first.
    df = make(["A", "A", "B", "A", "A", "C", "B", "C", "C"], times=[0, 5, 10, 15, 20, 61, 65, 70, 75])
    full, _ = partition_features(df, 60)
    first, _ = partition_features(df[df["ts"] < df["ts"].min() + pd.Timedelta(seconds=60)], 60)
    assert np.allclose(full.to_numpy(float)[:5], first.to_numpy(float), equal_nan=True)
    assert full.loc[5, "has_prev"] == 0  # the second partition starts fresh


def test_ping_pong_inside_a_partition():
    f, segment = partition_features(make(["A", "A", "B", "A", "A"]), 60)
    assert f.loc[2, "far_prev"] > 2  # B is far from both neighbours
    assert f.loc[2, "far_next"] > 2
    assert f.loc[2, "prev_next_close"] == 0  # and they are the same cell
    assert np.isnan(f.loc[0, "far_prev"])  # nothing before the first segment
    assert segment.tolist() == [0, 0, 1, 2, 2]
    assert segment_weights(segment).tolist() == [0.5, 0.5, 1, 0.5, 0.5]  # every segment counts once


def test_model_learns_a_ping_pong():
    f, _ = partition_features(make(["A", "A", "B", "A", "A", "B", "A", "A"]), 60)
    X = f.to_numpy(float)
    y = np.array([0, 0, 1, 0, 0, 1, 0, 0])
    p = make_model(min_leaf=1).fit(X, y).predict_proba(X)[:, 1]  # tiny data, so tiny leaves
    assert p[y == 1].min() > p[y == 0].max()
