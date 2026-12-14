# Helpers for the single-record filter (main task).

import numpy as np
import pandas as pd

# Only the record's own fields. Not the device, time, cell id or location,
# because the labels are made from those.
FIELDS = ["network", "rat_id", "cell_updated_flag", "device_interface_type", "server",
          "application_name", "message_name", "apn_name", "indoor", "celltype_name"]


def one_hot(df, columns=None):
    # every field=value becomes a 0/1 column, a missing value is its own value.
    # give the training columns to get the same columns for other data
    f = df[FIELDS].copy()
    f["cell_updated_flag"] = f["cell_updated_flag"].astype("Int64")  # 1 instead of 1.0
    f = f.astype("string").fillna("missing")
    X = pd.get_dummies(f, dtype="uint8", prefix_sep="=")
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


def score(y_true, y_pred):
    # recall = share of the bad records we catch
    # good_removed_pct = share of the good records we throw away
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = (y_true & y_pred).sum()
    fp = (~y_true & y_pred).sum()
    precision = tp / max(tp + fp, 1)
    recall = tp / y_true.sum()
    good_removed = fp / (~y_true).sum()
    return {"precision": round(float(precision), 3), "recall": round(float(recall), 3),
            "good_removed_pct": round(100 * float(good_removed), 2)}


def pick_threshold(y_true, proba, max_good_removed):
    # the lowest threshold that removes less than max_good_removed of the good
    # records (records with proba >= threshold are removed). inf = remove nothing
    y_true = np.asarray(y_true).astype(bool)
    proba = np.asarray(proba, dtype=float)
    n_good = (~y_true).sum()
    best = np.inf
    for t in sorted(set(proba), reverse=True):
        removed = ((proba >= t) & ~y_true).sum() / n_good
        if removed >= max_good_removed:
            break
        best = float(t)
    return best


def tree_to_filter(tree, columns, threshold):
    # the leaves of a fitted decision tree with P(bad) >= threshold, written like SQL
    t = tree.tree_
    rules = []

    def condition(col, is_one):
        field, value = col.split("=", 1)
        if value == "missing":
            if is_one:
                return f"{field} IS NULL"
            return f"{field} IS NOT NULL"
        if is_one:
            return f"{field} = '{value}'"
        return f"{field} <> '{value}'"

    def walk(node, conds):
        if t.children_left[node] == -1:  # a leaf
            value = t.value[node][0]
            if value[1] / value.sum() >= threshold:
                rules.append("(" + " AND ".join(conds) + ")")
            return
        col = columns[t.feature[node]]
        walk(t.children_left[node], conds + [condition(col, False)])
        walk(t.children_right[node], conds + [condition(col, True)])

    walk(0, [])
    if not rules:
        return "(no record is removed)"
    return "\nOR ".join(rules)


def pick_threshold_per_device(y_true, proba, devices, max_good_removed, share=0.8):
    # the lowest threshold where at least `share` of the devices remove less than
    # max_good_removed of their own good records. inf = remove nothing
    y_true = np.asarray(y_true).astype(bool)
    proba = np.asarray(proba, dtype=float)
    devices = np.asarray(devices)
    candidates = np.unique(proba)
    n_ok = np.zeros(len(candidates))
    for d in np.unique(devices):
        p = np.sort(proba[(devices == d) & ~y_true])
        if len(p) == 0:
            n_ok += 1
            continue
        removed = (len(p) - np.searchsorted(p, candidates, side="left")) / len(p)  # share with proba >= t
        n_ok += removed < max_good_removed
    ok = n_ok / len(np.unique(devices)) >= share
    if not ok.any():
        return np.inf
    return float(candidates[ok].min())
