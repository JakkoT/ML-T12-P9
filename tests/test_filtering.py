# Checks for the single-record filter helpers.

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.filtering import FIELDS, one_hot, pick_threshold, pick_threshold_per_device, score, tree_to_filter


def records(n):
    # n records where every field is "x"
    df = pd.DataFrame({f: ["x"] * n for f in FIELDS})
    df["cell_updated_flag"] = 0.0
    return df


def test_one_hot_missing_and_unseen_values():
    train = records(2)
    train["network"] = ["5G", "LTE"]
    train["cell_updated_flag"] = [1.0, None]
    X = one_hot(train)
    for col in ["network=5G", "network=LTE", "cell_updated_flag=1", "cell_updated_flag=missing"]:
        assert col in X.columns
    other = records(1)
    other["network"] = ["3G"]
    X_other = one_hot(other, X.columns)
    assert X_other["network=5G"].sum() == 0 and X_other["network=LTE"].sum() == 0


def test_score():
    s = score([1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0])
    assert s["recall"] == 0.5 and s["precision"] == 0.5 and s["good_removed_pct"] == 25.0


def test_pick_threshold():
    y = np.array([1] * 10 + [0] * 100)
    proba = np.r_[np.full(10, 0.9), np.full(4, 0.6), np.full(96, 0.1)]
    assert pick_threshold(y, proba, 0.05) == 0.6  # removes 4% of the good records
    assert pick_threshold(y, proba, 0.03) == 0.9
    assert pick_threshold(y, np.full(110, 0.5), 0.05) == np.inf  # all or nothing: remove nothing


def test_tree_to_filter():
    rng = np.random.default_rng(0)
    df = records(600)
    df["application_name"] = rng.choice(["EMM", "SIP", "Nsmf"], 600)
    df["server"] = rng.choice(["S1", "S2"], 600)
    y = ((df.application_name == "SIP") & (df.server == "S2")).astype(int)
    X = one_hot(df)
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    text = tree_to_filter(tree, list(X.columns), 0.5)
    assert "application_name = 'SIP'" in text and "server" in text


def test_pick_threshold_per_device():
    # device 1: 100 good at 0.1, 10 bad at 0.9. device 2: 92 good at 0.1, 8 good at 0.6.
    y = np.r_[np.zeros(100), np.ones(10), np.zeros(100)]
    proba = np.r_[np.full(100, 0.1), np.full(10, 0.9), np.full(92, 0.1), np.full(8, 0.6)]
    devices = np.r_[np.full(110, 1), np.full(100, 2)]
    assert pick_threshold(y, proba, 0.05) == 0.6  # 8 of 200 good records = 4% overall
    assert pick_threshold_per_device(y, proba, devices, 0.05, share=1.0) == 0.9  # but 8% of device 2
    assert pick_threshold_per_device(y, proba, devices, 0.05, share=0.5) == 0.6
