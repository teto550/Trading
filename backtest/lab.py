#!/usr/bin/env python3
"""
النسخة التجريبية "هادي ورخيص": محفظة وهمية جنب البوت. قياس بس، ومبتغيرش أي قرار أو حساب في البوت.

  python backtest/lab.py daily     # المقارنة من 28/12/2026 لحد آخر جلسة
  python backtest/lab.py calib     # مرة واحدة: الحظ لوحده بيعمل فرق قد إيه (من غير أي معلومة عن الفكرة نفسها)

الفكرة: البوت بيختار الأسهم الأقل تذبذبًا بس، ومبيبصش هي غالية ولا رخيصة. النسخة دي ترتيبها = نص للهدوء ونص للرخص
(السعر للقيمة الدفترية P/B، الأقل أحسن). كل حاجة تانية زي البوت بالظبط: الدخول والخروج والوقف والتكلفة وعدد الأسهم.

ليه الفكرة دي: كل الأفكار اللي بتعتمد على السعر اتجربت على التاريخ كذا مرة (hypo.py و swing.py)، فأي تجربة زيادة عليه
هتطلع حاجة "كويسة" بالصدفة. الـP/B معلومة جديدة ملهاش تاريخ قديم عندنا (بنجمعها أسبوعيًا من 23/11/2026)، فمينفعش
تتختبر على الماضي، والدليل الوحيد هو من هنا ورايح.

القواعد (مكتوبة 28/12/2026 قبل أول تنفيذ، يوم 29/12):
  - قرار قفلة أي يوم بيستخدم آخر لقطة P/B تاريخها نفس اليوم أو قبله. سهم من غير P/B بياخد ترتيب النص (0.5).
  - المقارنة: النسخة قصاد البوت بنفس المحاكي ومن نفس اليوم، وقصاد 500 نسخة وهمية "الرخص" فيها رقم عشوائي ثابت لكل سهم.
    لو النسخة الحقيقية مش أحسن من الوهمية يبقى الفرق حظ مش رخص.
  - بنحكم عند 60 و120 و245 جلسة بس:
      أخضر: كسبت البوت + أحسن من 95% من النسخ الوهمية + أقصى هبوط مش أسوأ من البوت بأكتر من 3 نقاط.
      أحمر: خسرت من البوت + أسوأ من 95% من النسخ الوهمية.
      غير كده: لسه مش محسوم.
  - مفيش نقل أوتوماتيك للبوت. القرار لديفيد.

الحظ بيعمل فرق قد إيه (calib يوم 28/12/2026، 134 بداية شهرية من 2012 × 100 نسخة وهمية):
  عشان تبقى أخضر لازم تكسب البوت بحوالي 4.5 نقطة عند 60 جلسة، و5.3 عند 120، و10.6 عند 245.
  نسخة وهمية (حظ بس) بتطلع أخضر في محطة واحدة على الأقل 9% من المرات. يعني الأخضر دليل كويس مش إثبات.
"""
import argparse
import glob
import json
import os
import zlib
from datetime import datetime

import numpy as np
import pandas as pd

import race
import swing as sw
import swing_core as sc

FUND_DIR = os.path.join(race.ROOT, "data", "fundamentals")
PB = 4                       # مكان price_book_fq في لقطة update_universe.py


def load_pb(names, dates, folder=None):
    """P/B لكل (يوم، سهم): آخر لقطة تاريخها <= اليوم. NaN لو مفيش."""
    out = np.full((len(dates), len(names)), np.nan)
    for f in sorted(glob.glob(os.path.join(folder or FUND_DIR, "*.json"))):
        day = pd.Timestamp(os.path.basename(f)[:10])
        with open(f, encoding="utf-8") as fh:
            snap = json.load(fh)
        v = [(snap.get(str(n).replace(".CA", "")) or [None] * (PB + 1))[PB] for n in names]
        out[np.asarray(dates >= day)] = [x if x is not None and x > 0 else np.nan for x in v]
    return out


def blend(S, cheap, w):
    """ترتيب جديد = (1-w) × ترتيب الهدوء + w × ترتيب الرخص. cheap: الأعلى أرخص، وNaN = ترتيب النص."""
    q = pd.DataFrame(np.where(np.isfinite(S), cheap, np.nan)).rank(axis=1, pct=True).fillna(0.5).values
    return pd.DataFrame(np.where(np.isfinite(S), (1 - w) * S + w * q, np.nan)).rank(axis=1, pct=True).values


def fake_cheap(seed, names, has):
    """رقم عشوائي ثابت لكل سهم، وبنفس الأسهم اللي ملهاش P/B."""
    v = np.array([np.random.default_rng([seed, zlib.crc32(str(n).encode())]).random() for n in names])
    return np.where(has, v, np.nan)


def _placebo(seed):
    g = race._G
    W = g["W"]
    S = blend(W["S"], fake_cheap(seed, W["names"], g["has"]), g["w"])
    return sc.simulate(race.with_scores(W, S), g["p"], 0, len(W["dates"]))[0]


def mdd(e):
    return (e / np.maximum.accumulate(e) - 1).min() * 100


def verdict(lab, bot, P, cfg):
    """(اللون، المحطة) من equity. اللون بيتحدد عند المحطات بس."""
    done = [c for c in cfg["checkpoints"] if c < len(bot)]
    if not done:
        return "wait", None
    c = done[-1]
    x, b, X = lab[c], bot[c], P[:, c]
    if x > b and x > np.percentile(X, 95) and mdd(lab[:c + 1]) >= mdd(bot[:c + 1]) - cfg["max_extra_drawdown"]:
        return "green", c
    return ("red" if x < b and x < np.percentile(X, 5) else "early"), c


def _held(D, trades):
    return [dict(name=str(D["names"][t["i"]]).replace(".CA", ""), since=str(D["dates"][t["et"]].date()), ret=round(t["ret"] * 100, 2))
            for t in trades if t.get("open")]


def update(C, H, L, V, O, liquid, lock, record=True, start=None, folder=None):
    """بيحسب التجربة من أول يوم لحد آخر جلسة ويكتب race/lab.json. signals_report بينادي عليها كل يوم."""
    cfg = race.load("lab_config.json")
    p = {**sc.DEFAULT, **race.load("config.json")["params"]}
    day = pd.Timestamp(start or cfg["start"])
    if day not in C.index:
        raise ValueError(f"جلسة بداية التجربة {day.date()} مش في البيانات (آخر جلسة {C.index[-1].date()})")
    D = race.build(C, H, L, V, O, liquid, lock)
    s = int(C.index.get_loc(day))
    W = race.cut(D, s)
    W["base_ok"] = D["base_ok"][s:]
    T, w = len(W["dates"]), cfg["weight"]
    pb = load_pb(W["names"], W["dates"], folder)
    has = np.isfinite(pb)
    if has[-1][np.isfinite(W["S"][-1])].mean() < 0.5:
        raise ValueError("أكتر من نص الأسهم من غير P/B")
    bot, _e, bt_ = sc.simulate(W, p, 0, T)
    lab, _e, lt = sc.simulate(race.with_scores(W, blend(W["S"], -pb, w)), p, 0, T)
    P = np.stack(race.pool(_placebo, range(cfg["n_placebo"]), W=W, p=p, has=has, w=w))
    state, cp = verdict(lab, bot, P, cfg)
    pct = lambda e: (e - 1) * 100  # noqa: E731
    lo, hi = np.percentile(pct(P), [5, 95], axis=0)
    beat = ((P < lab).mean(axis=0) + (P == lab).mean(axis=0) / 2) * 100
    out = dict(updated=f"{datetime.now(race.TZ):%Y-%m-%d %H:%M}", name=cfg["name"], sessions=T - 1, state=state, checkpoint=cp,
               checkpoints=cfg["checkpoints"], n_placebo=len(P), pb_date=max(os.path.basename(f)[:10] for f in glob.glob(os.path.join(folder or FUND_DIR, "*.json"))),
               mdd_bot=round(float(mdd(bot)), 2), mdd_lab=round(float(mdd(lab)), 2), held_bot=_held(W, bt_), held_lab=_held(W, lt),
               rows=[dict(d=str(d.date()), bot=round(float(pct(bot)[i]), 3), lab=round(float(pct(lab)[i]), 3), lo=round(float(lo[i]), 3),
                          hi=round(float(hi[i]), 3), beat=round(float(beat[i]), 1)) for i, d in enumerate(W["dates"])])
    if record:
        race.dump("lab.json", out)
    return out


STATE_AR = {"wait": "لسه بدري", "early": "لسه مش محسوم", "green": "كسبت البوت، والقرار ليك", "red": "خسرت من البوت، والأحسن نوقفها"}


def line(x):
    """سطر واحد للرسالة اليومية."""
    r, n = x["rows"][-1], x["sessions"]
    if not n:
        return f"🧪 النسخة التجريبية ({x['name']}): بدأت من قفلة {r['d']}، وأول تنفيذ في الجلسة الجاية."
    nxt = next((c for c in x["checkpoints"] if c > n), None)
    return (f"🧪 النسخة التجريبية ({x['name']}، {n} جلسة): {r['lab']:+.1f}% والبوت من نفس اليوم {r['bot']:+.1f}%. الحالة: {STATE_AR[x['state']]}"
            + (f"، المحطة الجاية بعد {nxt - n} جلسة." if nxt else "."))


# ============================================================
# الحظ بيعمل فرق قد إيه
# ============================================================
def _hist(seed):
    g = race._G
    D, p, n = g["D"], g["p"], g["n"]
    X = D if seed is None else race.with_scores(D, blend(D["S"], fake_cheap(seed, D["names"], True), g["w"]))
    return np.stack([sc.simulate(race.cut(X, t), p, 0, n + 1)[0][:n + 1] for t in g["starts"]])


def calib(a):
    cfg = race.load("lab_config.json")
    p = {**sc.DEFAULT, **race.load("config.json")["params"]}
    D = race.build(*sw.load_data(a))
    dts, cps = D["dates"], cfg["checkpoints"]
    n = max(cps)
    first = pd.Series(np.arange(len(dts)), index=dts).groupby([dts.year, dts.month]).first().values
    ok = np.isfinite(D["S"]).sum(axis=1) >= 30
    starts = [int(t) for t in first if ok[t] and dts[t] >= pd.Timestamp("2012-01-01") and t + n < len(dts)]
    res = np.stack(race.pool(_hist, [None] + list(range(9000, 9000 + a.n)), D=D, p=p, n=n, w=cfg["weight"], starts=starts))
    B, X = res[0], res[1:]
    G = np.zeros(X.shape[:2], bool)
    out = {"starts": len(starts), "n": len(X)}
    for c in cps:
        gap = (X[:, :, c] - B[:, c]) * 100
        green = np.stack([[verdict(X[i, j, :c + 1], B[j, :c + 1], X[:, j, :c + 1], cfg)[0] == "green" for j in range(len(starts))] for i in range(len(X))])
        G |= green
        out[c] = dict(gap_sd=float(gap.std(axis=0).mean()), need=float(np.median(np.maximum(0, np.percentile(gap, 95, axis=0)))),
                      green_by_luck=float(green.mean() * 100))
    out["any_green_by_luck"] = float(G.mean() * 100)
    print("CALIB", json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["daily", "calib"])
    ap.add_argument("--source", default="yfinance")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("-n", type=int, default=100)
    a = ap.parse_args()
    if a.cmd == "calib":
        return calib(a)
    import backtest as bt
    import egxdata
    now = datetime.now(race.TZ)
    C, H, L, V, O, _l, _k = sw.load_data(a)
    if not egxdata.session_closed(now):
        keep = C.index.date != now.date()
        C, H, L, V, O = (x[keep] for x in (C, H, L, V, O))
    C, H, L, V, O, note = egxdata.extend_panel(C, H, L, V, O, now)
    print(note or "")
    _f, _m, _n, _noc, lock, liquid, _fl = bt.build_features(C, H, L, V, O, a.min_turnover)
    x = update(C, H, L, V, O, liquid, lock)
    print(json.dumps(x, ensure_ascii=False))
    print(line(x))


if __name__ == "__main__":
    main()
