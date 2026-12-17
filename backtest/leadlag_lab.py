#!/usr/bin/env python3
"""تجربة مؤقتة: أنهي طريقة لاختيار الأسهم المرتبطة بتصمد على فترة محدش شافها (holdout 2026)."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import leadlag as lm  # noqa: E402

SEL_TRAIN_END = os.environ.get("LAB_TRAIN_END", "2024-07-01")
HOLD = os.environ.get("LAB_HOLD", "2026-01-01")


def fut(X, lag):
    f = np.full_like(X, np.nan)
    if lag == 1:
        f[:-1] = X[1:]
    else:
        f[:-2] = X[1:-1] + X[2:]
    return f


def variant(C, V, O, liquid, lead_excess, trade_filter, min_tov_follow, entry_open):
    C = C[C.index >= pd.Timestamp(lm.START)]
    V, O = V.reindex_like(C), O.reindex_like(C)
    liquid = liquid.reindex_like(C).fillna(False).astype(bool)
    R, X, mkt = lm.excess_returns(C, liquid)
    names = [c.replace(".CA", "") for c in C.columns]
    follow_ok = liquid.copy()
    if min_tov_follow:
        tov = (C * V).rolling(20, min_periods=15).median()
        follow_ok &= tov >= min_tov_follow
    if trade_filter:
        follow_ok &= (V > 0) & R.ne(0)
    if entry_open:
        # الدخول بافتتاح t+1: عائد t+1 = قفلة/افتتاح بدل قفلة/قفلة امبارح
        oc = np.log(C / O).where(O > 0)
        oc = oc.where(oc.abs() <= 0.25)
        moc = oc.where(liquid).median(axis=1)
        Xo = oc.sub(moc, axis=0)
    Xv = X.where(follow_ok).values
    Rl = (R.sub(mkt, axis=0) if lead_excess else R)
    T = len(C)
    dates = C.index
    hold = np.asarray(dates >= pd.Timestamp(HOLD))
    train = np.asarray(dates < pd.Timestamp(SEL_TRAIN_END))
    sd = Rl[train].std()
    thr = np.maximum(lm.MIN_MOVE, lm.SIGMA_K * sd.fillna(1).values)
    lok = liquid.values
    LR = Rl.values
    sel = ~hold
    pairs = lm.scan(LR[sel], thr, lok[sel], Xv[sel], train[sel], names, names)
    plac = [lm.scan(LR[sel], thr, lok[sel], Xv[sel], train[sel], names, names, shift=s) for s in (41, 97, 173)]
    cut, share = lm.calibrate(pairs, plac)
    kept = [p for p in pairs if p["hit_test"] >= cut]
    by_cut = {}

    # holdout: نفس تعريف التابع، والخروج بقفلة t+lag
    if entry_open:
        Xe1 = Xo.where(follow_ok).values
        X1 = np.full_like(Xv, np.nan)
        X1[:-1] = Xe1[1:]
        X2 = np.full_like(Xv, np.nan)
        X2[:-2] = Xe1[1:-1] + Xv[2:]
        F = {1: X1, 2: X2}
    else:
        F = {1: fut(Xv, 1), 2: fut(Xv, 2)}
    col = {n: i for i, n in enumerate(names)}

    def evaluate(ps):
        res = []
        for p in ps:
            j, k = col[p["leader"]], col[p["follower"]]
            r = LR[:, j]
            ev = hold & np.isfinite(r) & (np.abs(r) >= thr[j]) & lok[:, j]
            idx = np.where(ev)[0]
            d = 1 if p["dir"] == "same" else -1
            for t in idx:
                o = F[p["lag"]][t, k]
                if np.isfinite(o):
                    res.append((np.sign(r[t]) * d * o, np.sign(r[t])))
        if not res:
            return "n=0"
        a = np.array(res)
        up, dn = a[a[:, 1] > 0, 0], a[a[:, 1] < 0, 0]
        f = lambda z: f"{(z > 0).mean() * 100:.0f}% avg {z.mean() * 100:+.2f}% n={len(z)}" if len(z) else "n=0"  # noqa: E731
        return f"all {f(a[:, 0])} | leader-up {f(up)} | leader-down {f(dn)}"

    pl_kept = [[p for p in pl if p["hit_test"] >= cut] for pl in plac]
    for c in (60.0, 65.0, 70.0, 75.0):
        ks = [p for p in pairs if p["hit_test"] >= c]
        by_cut[c] = f"{len(ks)} pairs (placebo {[sum(1 for p in pl if p['hit_test'] >= c) for pl in plac]}) -> {evaluate(ks)}"
    return {"by_cut": by_cut, "pairs": len(pairs), "kept": len(kept), "cut": cut, "chance": share,
            "placebo": [len(x) for x in plac], "hold": evaluate(kept),
            "hold_placebo": " || ".join(evaluate(x) for x in pl_kept)}


def main():
    import backtest as bt
    import egxdata
    panel = bt.fetch_yfinance(bt.load_tickers())
    C, H, L, V, O = bt.clean_panel(panel)
    C, H, L, V, O, note = egxdata.extend_panel(C, H, L, V, O, live=False)
    _f, _m, _n, _noc, _lock, liquid, _fl = bt.build_features(C, H, L, V, O, 1_000_000)
    print("data", C.index[0].date(), "→", C.index[-1].date(), C.shape, flush=True)
    print("train end", SEL_TRAIN_END, "holdout from", HOLD)
    for name, kw in [
        ("A current", dict(lead_excess=False, trade_filter=False, min_tov_follow=0, entry_open=False)),
        ("E raw + traded + 3M", dict(lead_excess=False, trade_filter=True, min_tov_follow=3e6, entry_open=False)),
    ]:
        r = variant(C, V, O, liquid, **kw)
        print(f"\n### {name}", flush=True)
        for k, v in r.items():
            if k == "by_cut":
                for c, txt in v.items():
                    print(f"  cut {c}: {txt}")
            else:
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
