#!/usr/bin/env python3
"""
الأسهم المرتبطة ببعض (lead-lag): لما سهم "قايد" يتحرك جامد في يوم، هل سهم "تابع" بيتحرك وراه الجلسة اللي بعدها؟

إزاي بيتحسب (كله على قفلات يومية، والتابع بيتقاس بعائده فوق/تحت السوق عشان "السوق كله طلع" ميتحسبش):
  1) الحدث: القايد اتحرك يوم t أكتر من max(3%، 2 × تذبذبه اليومي). الاتجاه = اتجاه حركته.
  2) النتيجة: عائد التابع فوق السوق في الجلسة t+1 (lag 1)، أو مجموع t+1 و t+2 (lag 2).
  3) تدريب (لحد TRAIN_END) واختبار (بعده) منفصلين: الزوج بيتقبل بس لو نجح في الاتنين.
     الاختبار على فترة الموديل ماشافهاش، فده اللي بيقلل "الصدفة".
  4) placebo: نفس الخطوات بس تواريخ أحداث القايد متزحلقة عشوائي. عدد الأزواج اللي بتعدّي فيه = تقدير
     لعدد الأزواج اللي ممكن تعدّي بالصدفة بس، وبيتكتب في التقرير جنب العدد الحقيقي.

القادة كمان بيشملوا الاقتصاد الكلي من Yahoo (الدولار/الجنيه، برنت، الدهب)، فدي "السيناريوهات":
مثلاً "لما الدولار يطلع 1%+ في يوم، السهم ده بيطلع فوق السوق بكره X% من المرات".

الناتج: signals/leadlag.json (بيقراه movers_live.py و news_watch.py) + backtest/results/report_leadlag_latest.md
⚠️ ده إحصاء من الماضي: نسبة "صح" مش ضمان، والعلاقات بتتغير. عشان كده بيتعاد بناؤه كل أسبوع.
"""
import argparse
import json
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "signals", "leadlag.json")
REPORT = os.path.join(HERE, "results", "report_leadlag_latest.md")
TZ = ZoneInfo("Africa/Cairo")

START = "2019-01-01"
TRAIN_END = os.environ.get("LEADLAG_TRAIN_END", "2025-01-01")
MIN_MOVE = 0.03          # أقل حركة للقايد (سهم)
SIGMA_K = 2.0            # أو 2 × تذبذبه، أيهما أكبر
MACRO = {"usd": ("EGP=X", 0.01, "الدولار/الجنيه"), "brent": ("BZ=F", 0.03, "خام برنت"),
         "gold": ("GC=F", 0.02, "الدهب")}
# شروط القبول
TR_N, TR_HIT, TR_AVG, TR_T = 20, 0.62, 0.006, 3.0
TE_N, TE_HIT, TE_AVG = 10, 0.60, 0.005
MAX_PER_LEADER = 5
MAX_PAIRS = 80
# نسبة صح في الاختبار. 17/12/2026: اتجرّب على فترات الموديل ماشافهاش خالص (2026 لوحدها، ومن 7/2025):
# الأزواج اللي عدّت بـ65% (اللي كانت بتتبعت) جابت 51-54% بس (قريب من الصدفة، ومتوسط +0.2-0.4%)،
# أما اللي عدّت بـ75%+ جابت 56-65% ومتوسط +0.8%، والـplacebo عندها تقريبًا صفر. فالحد الأدنى بقى 75%.
CUTOFFS = (75.0, 77.5, 80.0)
MAX_CHANCE = 0.25        # أقصى نسبة متوقعة إنها صدفة (من الـplacebo) في القايمة اللي بتتبعت


def excess_returns(C, liquid):
    """عائد كل سهم يومي (log) وعائده فوق متوسط السوق (median للأسهم السايلة)."""
    R = np.log(C / C.shift(1))
    R = R.where(R.abs() <= 0.25)
    mkt = R.where(liquid).median(axis=1)
    X = R.sub(mkt, axis=0)
    return R, X, mkt


def _stats(sig, out):
    """sig: (E,) اتجاه الحدث ±1، out: (E,N) عائد التابعين. بيرجّع n, hit, avg, t لكل تابع بعد ضبط الاتجاه."""
    a = out * sig[:, None]
    ok = np.isfinite(a)
    n = ok.sum(axis=0)
    a0 = np.where(ok, a, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = a0.sum(axis=0) / n
        hit = (a0 > 0).sum(axis=0) / n
        var = (np.where(ok, (a - avg) ** 2, 0.0)).sum(axis=0) / np.maximum(n - 1, 1)
        t = avg / np.sqrt(var / n)
    return n, hit, avg, t


def scan(lead_R, lead_thr, lead_ok, X, train_mask, names, lead_names, lags=(1, 2), shift=0):
    """lead_R: (T,M) عائد القادة، lead_thr: (M,) حد الحدث، lead_ok: (T,M) القايد صالح.
    X: (T,N) عائد التابعين فوق السوق. shift≠0 = placebo (تواريخ الأحداث متزحلقة).
    بيرجّع list of dict للأزواج اللي عدّت الشرطين."""
    T, M = lead_R.shape
    Xv = X
    fut = {}
    for lag in lags:
        f = np.full_like(Xv, np.nan)
        if lag == 1:
            f[:-1] = Xv[1:]
        else:
            f[:-2] = Xv[1:-1] + Xv[2:]
        fut[lag] = f
    pairs = []
    for j in range(M):
        r = lead_R[:, j]
        ev = np.isfinite(r) & (np.abs(r) >= lead_thr[j]) & lead_ok[:, j]
        if shift:
            ev = np.roll(ev, shift)
            r = np.roll(r, shift)
        idx = np.where(ev)[0]
        if len(idx) < TR_N:
            continue
        sig = np.sign(r[idx])
        tr = train_mask[idx]
        best = []
        for lag in lags:
            out = fut[lag][idx]
            n1, h1, a1, t1 = _stats(sig[tr], out[tr])
            # اتجاه الزوج من التدريب: نفس اتجاه القايد (same) أو عكسه (opp)
            d = np.where(a1 >= 0, 1.0, -1.0)
            n1, h1, a1, t1 = _stats(sig[tr], out[tr] * d[None, :])
            n2, h2, a2, _t2 = _stats(sig[~tr], out[~tr] * d[None, :])
            good = ((n1 >= TR_N) & (h1 >= TR_HIT) & (a1 >= TR_AVG) & (t1 >= TR_T)
                    & (n2 >= TE_N) & (h2 >= TE_HIT) & (a2 >= TE_AVG))
            for k in np.where(good)[0]:
                if names[k] == lead_names[j]:
                    continue
                best.append({"leader": lead_names[j], "follower": names[k], "lag": int(lag),
                             "dir": "same" if d[k] > 0 else "opp", "thr": round(float(lead_thr[j]) * 100, 2),
                             "n_train": int(n1[k]), "hit_train": round(float(h1[k]) * 100, 1),
                             "avg_train": round(float(a1[k]) * 100, 2), "t_train": round(float(t1[k]), 2),
                             "n_test": int(n2[k]), "hit_test": round(float(h2[k]) * 100, 1),
                             "avg_test": round(float(a2[k]) * 100, 2)})
        # لو نفس التابع عدّى في lag 1 و 2 خد الأقوى في الاختبار
        keep = {}
        for b in best:
            k = b["follower"]
            if k not in keep or (b["hit_test"], b["n_test"]) > (keep[k]["hit_test"], keep[k]["n_test"]):
                keep[k] = b
        sel = sorted(keep.values(), key=lambda b: (-b["hit_test"] * np.sqrt(b["n_test"]), -b["avg_test"]))
        pairs += sel[:MAX_PER_LEADER]
    return pairs


def leaders_from_stocks(R, liquid, train_mask):
    sd = R[train_mask].std()
    thr = np.maximum(MIN_MOVE, SIGMA_K * sd.fillna(1).values)
    return R.values, thr, liquid.values, [c.replace(".CA", "") for c in R.columns]


def macro_leaders(index, fetch):
    """fetch(ticker) -> Series يومي. بيرجّع (T,K) عوائد على تواريخ EGX + حدود + أسماء."""
    cols, thr, names = [], [], []
    for key, (tk, th, _ar) in MACRO.items():
        try:
            s = fetch(tk)
        except Exception as e:  # noqa: BLE001
            print(f"[leadlag] macro {key} فشل: {str(e)[:120]}")
            continue
        if s is None or len(s) < 300:
            print(f"[leadlag] macro {key}: مفيش بيانات كفاية")
            continue
        s = s[~s.index.duplicated(keep="last")].sort_index()
        a = s.reindex(s.index.union(index)).ffill().reindex(index)
        cols.append(np.log(a / a.shift(1)).values)
        thr.append(th)
        names.append("@" + key)
    if not cols:
        return None
    R = np.column_stack(cols)
    return R, np.array(thr), np.isfinite(R), names


def yahoo_close(tk):
    import yfinance as yf
    h = yf.Ticker(tk).history(period="max", interval="1d", auto_adjust=True)
    s = h["Close"].copy()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s.where(s > 0)


def build(C, liquid, macro_fetch=None, start=START, train_end=TRAIN_END, placebo_shifts=(41, 97, 173)):
    C = C[C.index >= pd.Timestamp(start)]
    liquid = liquid.reindex_like(C).fillna(False).astype(bool)
    R, X, _mkt = excess_returns(C, liquid)
    # التابع لازم يكون سايل يوم الدخول (t+1)، وإلا مش هتعرف تشتريه
    Xv = X.where(liquid).values
    train = np.asarray(C.index < pd.Timestamp(train_end))
    names = [c.replace(".CA", "") for c in C.columns]
    LR, thr, lok, lnames = leaders_from_stocks(R, liquid, train)
    pairs = scan(LR, thr, lok, Xv, train, names, lnames)
    plac = [scan(LR, thr, lok, Xv, train, names, lnames, shift=s) for s in placebo_shifts]
    cut, share = calibrate(pairs, plac)
    kept = [p for p in pairs if p["hit_test"] >= cut]
    mpairs, mplac, mcut, mshare = [], [], CUTOFFS[0], None
    if macro_fetch is not None:
        m = macro_leaders(C.index, macro_fetch)
        if m is not None:
            mR, mthr, mok, mnames = m
            mpairs = scan(mR, mthr, mok, Xv, train, names, mnames)
            mplac = [scan(mR, mthr, mok, Xv, train, names, mnames, shift=s) for s in placebo_shifts]
            mcut, mshare = calibrate(mpairs, mplac)
            mpairs = [p for p in mpairs if p["hit_test"] >= mcut]
    allp = sorted(kept, key=lambda b: (-b["hit_test"] * np.sqrt(b["n_test"])))[:MAX_PAIRS]
    return {"built": datetime.now(TZ).strftime("%Y-%m-%d %H:%M"), "data_end": str(C.index[-1].date()),
            "start": start, "train_end": train_end, "pairs": allp, "macro": mpairs,
            "passed_before_cut": len(pairs), "cutoff": cut, "chance_share": share,
            "placebo_stock": [len(x) for x in plac], "placebo_macro": [len(x) for x in mplac],
            "macro_cutoff": mcut, "macro_chance_share": mshare,
            "rules": {"min_move": MIN_MOVE * 100, "sigma_k": SIGMA_K, "train": [TR_N, TR_HIT, TR_AVG, TR_T],
                      "test": [TE_N, TE_HIT, TE_AVG]}}


def calibrate(pairs, placebos):
    """أقل حد لنسبة صح في الاختبار يخلّي عدد أزواج الصدفة المتوقع (متوسط الـplacebo) ≤ MAX_CHANCE من القايمة.
    بيرجّع (الحد، نسبة الصدفة المتوقعة). لو مفيش حد ينفع: أعلى حد (والقايمة غالبًا فاضية)."""
    for c in CUTOFFS:
        real = sum(1 for p in pairs if p["hit_test"] >= c)
        chance = float(np.mean([sum(1 for p in pl if p["hit_test"] >= c) for pl in placebos])) if placebos else 0.0
        if real and chance <= MAX_CHANCE * real:
            return c, round(chance / real, 2)
    return 101.0, None


def report_md(res):
    sh = res.get("chance_share")
    msh = res.get("macro_chance_share")
    lines = [f"# Lead-lag (الأسهم المرتبطة) - {res['built']}", "",
             f"- بيانات لحد {res['data_end']}، تدريب {res['start']} → {res['train_end']}، اختبار بعدها",
             f"- أزواج عدّت التدريب والاختبار: {res.get('passed_before_cut')} | بالصدفة (placebo، تواريخ متزحلقة): "
             f"{res['placebo_stock']}",
             f"- المعتمد (صح في الاختبار ≥ {res.get('cutoff')}%): **{len(res['pairs'])}** زوج، "
             f"المتوقع إنه صدفة منهم حوالي {'—' if sh is None else f'{sh * 100:.0f}%'}",
             f"- سيناريوهات اقتصاد كلي (الدولار/برنت/الدهب): **{len(res['macro'])}** | بالصدفة: {res['placebo_macro']} "
             f"| صدفة متوقعة {'—' if msh is None else f'{msh * 100:.0f}%'}", "",
             "| القايد | التابع | lag | الاتجاه | حد | تدريب صح% (n) | اختبار صح% (n) | متوسط اختبار% |",
             "|---|---|---|---|---|---|---|---|"]
    for b in res["pairs"] + res["macro"]:
        lines.append(f"| {b['leader']} | {b['follower']} | {b['lag']} | {b['dir']} | {b['thr']}% | "
                     f"{b['hit_train']} ({b['n_train']}) | {b['hit_test']} ({b['n_test']}) | {b['avg_test']} |")
    return "\n".join(lines) + "\n"


def load(path=OUT):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def followers_of(ll, leader):
    """أزواج القايد ده (سهم أو @usd ...)."""
    if not ll:
        return []
    return [p for p in ll.get("pairs", []) + ll.get("macro", []) if p["leader"] == leader]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--no-macro", action="store_true")
    a = ap.parse_args()
    import backtest as bt
    import egxdata
    panel = bt.fetch_yfinance(bt.load_tickers())
    C, H, L, V, O = bt.clean_panel(panel)
    C, H, L, V, O, note = egxdata.extend_panel(C, H, L, V, O, live=False)
    if note:
        print(note)
    _f, _m, _n, _noc, _lock, liquid, _fl = bt.build_features(C, H, L, V, O, a.min_turnover)
    res = build(C, liquid, None if a.no_macro else yahoo_close)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    md = report_md(res)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
