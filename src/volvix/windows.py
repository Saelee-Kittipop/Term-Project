"""Rolling windows of [RS24] (train 3024 / validation 756 / test 252, step 252) with a label purge [LdP18]."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Window:
    k: int
    train: np.ndarray        # panel row positions of forecast origins
    val: np.ndarray
    test: np.ndarray

    def summary(self, dates: pd.DatetimeIndex) -> dict:
        f = lambda a: (str(dates[a[0]].date()), str(dates[a[-1]].date()), int(len(a)))
        return {"k": self.k, "train": f(self.train), "val": f(self.val), "test": f(self.test)}


def eligible_origins(panel: pd.DataFrame, lookback: int, test_end: str) -> np.ndarray:
    """Origins with a full feature history and a complete target that ends on or before test_end."""
    feat_ok = panel["lagged_vol"].notna().to_numpy()
    full_hist = pd.Series(feat_ok).rolling(lookback).sum().to_numpy() == lookback
    y_ok = panel["y"].notna().to_numpy() & (panel["y_end"] <= pd.Timestamp(test_end)).to_numpy()
    return np.flatnonzero(full_hist & y_ok)


def make_windows(origins: np.ndarray, n_train: int, n_val: int, n_test: int, purge: int) -> list[Window]:
    """Consecutive blocks of eligible origins. The last `purge` origins of the training and validation blocks are
    dropped, so no target (t+1..t+h) of an earlier block overlaps a target of the next block when purge >= h - 1."""
    out = []
    k = 0
    while True:
        s = k * n_test
        tr = origins[s:s + n_train]
        va = origins[s + n_train:s + n_train + n_val]
        te = origins[s + n_train + n_val:s + n_train + n_val + n_test]
        if len(tr) < n_train or len(va) < n_val or len(te) == 0:
            break
        out.append(Window(k, tr[:-purge] if purge else tr, va[:-purge] if purge else va, te))
        k += 1
    return out


def check_no_overlap(w: Window, panel: pd.DataFrame, horizon: int) -> None:
    """Assert target intervals of train / val / test never overlap (raises AssertionError)."""
    pos = np.arange(len(panel))
    end = lambda a: pos[a] + horizon
    assert end(w.train).max() < w.val.min() + 1, "train targets reach into validation targets"
    assert end(w.val).max() < w.test.min() + 1, "validation targets reach into test targets"
