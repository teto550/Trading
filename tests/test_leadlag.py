"""تجربة leadlag على داتا مصطنعة: علاقة مزروعة لازم تتلقط، والضوضاء لوحدها متطلعش أزواج كتير."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backtest"))
import leadlag as ll  # noqa: E402


def panel(T=1700, N=50, plant=True, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=T)
    r = rng.standard_t(4, size=(T, N)) * 0.012
    r += rng.normal(0, 0.008, size=(T, 1))          # عامل السوق
    if plant:
        a = r[:, 0]
        big = np.abs(a) >= 0.03
        r[1:, 1] += np.where(big[:-1], 0.6 * a[:-1], 0)       # B بيتبع A بكره
        r[1:, 2] -= np.where(big[:-1], 0.5 * a[:-1], 0)       # C عكس A
    C = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx,
                     columns=[f"S{i:02d}.CA" for i in range(N)])
    liquid = pd.DataFrame(True, index=idx, columns=C.columns)
    return C, liquid


def macro_fetch_factory(C):
    rng = np.random.default_rng(9)
    s = pd.Series(30 * np.exp(np.cumsum(rng.normal(0, 0.006, len(C)))), index=C.index)

    def f(_tk):
        return s
    return f


def test_planted_found():
    C, liq = panel()
    res = ll.build(C, liq, macro_fetch_factory(C), train_end="2023-06-01")
    got = {(p["leader"], p["follower"], p["dir"]) for p in res["pairs"]}
    assert ("S00", "S01", "same") in got, got
    assert ("S00", "S02", "opp") in got, got
    assert len(res["pairs"]) <= 6, res["pairs"]
    assert max(res["placebo_stock"]) <= 3, res["placebo_stock"]
    assert ll.followers_of(res, "S00")


def test_noise_only():
    C, liq = panel(plant=False, seed=5)
    res = ll.build(C, liq, None, train_end="2023-06-01")
    assert len(res["pairs"]) <= 2, res["pairs"]


if __name__ == "__main__":
    test_planted_found()
    test_noise_only()
    print("leadlag tests OK")
