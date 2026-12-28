#!/usr/bin/env python3
"""
حكم أسرع على محرك التذبذب المنخفض بدل ما نستنى 6-12 شهر. مبيغيرش أي قرار في البوت.

  python backtest/race.py history   # مرة واحدة: امتحان على بيانات الإعدادات ما اتختارتش عليها
  python backtest/race.py daily     # كل يوم: سباق حي من 27/12/2026 ضد 500 محفظة عشوائية

المقارنة دايمًا بمحافظ عشوائية بتمشي بنفس القواعد بالظبط (نفس الدخول والخروج والتكلفة وعدد الأسهم)، والفرق الوحيد
إن ترتيب الأسهم عشوائي. كده بنقيس اختيار الأسهم نفسه مش طلوع السوق.

شروط الامتحان التاريخي (مكتوبة 27/12/2026 قبل أي تشغيل):
  أ) البورصة المصرية قبل 2012 (الإعدادات اتختارت على 2012 وبعدها): عائد البوت أعلى من 80%+ من العشوائي.
  ب) أسواق تانية بنفس الإعدادات من غير أي تعديل (السعودية، قطر، الكويت، الإمارات، تركيا، باكستان):
     أعلى من نص العشوائي في 4 أسواق على الأقل، واحتمال الصدفة المجمّع (Stouffer) أقل من 5%.
  أ + ب = "عدّى"، واحد بس = "نص دليل"، ولا واحد = "سقط". 2012+ في مصر للعلم بس لأنها متشافة قبل كده.

شروط السباق الحي (بنبص عند 20 و40 و60 و120 جلسة بس، عشان كتر البص بيعمل نتايج بالصدفة):
  "الفرق" = عائد البوت - متوسط العشوائي، بعد شيل تأثير طلوع/نزول السوق (بيتا ثابتة محسوبة من قبل 2022).
  أحمر: الفرق أسوأ من أسوأ 5% من بدايات البوت التاريخية قبل 2022 لنفس المدة.
  أخضر: الفرق أعلى من 90% من المحافظ العشوائية.
  غير كده: لسه بدري.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from datetime import datetime
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
import backtest as bt  # noqa: E402
import swing as sw  # noqa: E402
import swing_core as sc  # noqa: E402

RACE = os.environ.get("RACE_DIR") or os.path.join(ROOT, "race")
EPOCH = pd.Timestamp("2000-01-01")
TZ = ZoneInfo("Africa/Cairo")
Y = pd.Timestamp
SMOOTH = 60                  # نفس مدة حساب التذبذب، عشان الترتيب العشوائي يتغير بنفس البطء
ROWS = ("dates", "C", "O", "rc", "oc", "co", "lc", "gap", "hs", "vscale", "idx", "breadth", "atr", "sma50", "S", "ok_in", "mkt")
# سوق TradingView: (لاحقة Yahoo حسب البورصة، أقل تداول يومي بالعملة المحلية ≈ 100 ألف دولار بأسعار 2018)
MARKETS = {
    "ksa": ("السعودية", {"TADAWUL": ".SR"}, 375e3),
    "qatar": ("قطر", {"QSE": ".QA"}, 364e3),
    "kuwait": ("الكويت", {"KSE": ".KW"}, 30e6),          # الأسعار بالفلس
    "uae": ("الإمارات", {"DFM": ".AE", "ADX": ".AD"}, 367e3),
    "turkey": ("تركيا", {"BIST": ".IS"}, 480e3),
    "pakistan": ("باكستان", {"PSX": ".KA"}, 12e6),
}
MAX_TICKERS = 250


def load(name, default=None):
    try:
        with open(os.path.join(RACE, name), encoding="utf-8") as fh:
            return json.load(fh)
    except OSError:
        return default


def dump(name, obj):
    os.makedirs(RACE, exist_ok=True)
    path = os.path.join(RACE, name)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=float)
    os.replace(path + ".tmp", path)


# ============================================================
# المحافظ العشوائية
# ============================================================
def noise(seed, names, dates):
    """رقم عشوائي لكل (سهم، يوم) ثابت للأبد: مبيتغيرش لو ضفنا أيام أو أسهم جديدة."""
    day = (dates - EPOCH).days.values
    n = int(day[-1]) + 1
    return np.column_stack([np.random.default_rng([seed, zlib.crc32(str(c).encode())]).random(n, dtype=np.float32)[day]
                            for c in names])


def random_scores(seed, names, dates, liquid):
    R = pd.DataFrame(noise(seed, names, dates)).rolling(SMOOTH, min_periods=1).mean()
    return R.where(liquid).rank(axis=1, pct=True).values


def cut(D, a):
    """نفس البيانات من اليوم a (أسرع بكتير لما السباق قصير)."""
    out = {k: (v[a:] if k in ROWS else v) for k, v in D.items()}
    out["reg"] = {k: v[a:] for k, v in D["reg"].items()}
    out["order"] = D["order"][a:]
    return out


def with_scores(D, S):
    ok = D["base_ok"] & np.isfinite(S)
    order = []
    for t in range(len(S)):
        ii = np.where(ok[t] & (S[t] >= 0.80))[0]
        order.append(ii[np.argsort(-S[t, ii])])
    return dict(D, S=S, ok_in=ok, order=order)


def rets(eq, t0):
    """عائد يومي من equity بيبدأ بـ1 (أول يوم مفيهوش تداول)."""
    e = eq[t0:]
    return np.concatenate([[e[0] - 1], e[1:] / e[:-1] - 1])


_G = {}


def _full(seed):
    D, p, t0, liq = _G["D"], _G["p"], _G["t0"], _G["liq"]
    eq, _ex, tr = sc.simulate(with_scores(D, random_scores(seed, D["names"], D["dates"], liq)), p, t0, len(D["dates"]))
    return rets(eq, t0).astype(np.float32), len(tr)


def _starts(seed):
    """نفس السباق الحي بالظبط، بس بدايته كل شهر في التاريخ. seed=None يعني البوت."""
    D, p, liq, st, n = _G["D"], _G["p"], _G["liq"], _G["starts"], _G["horizon"]
    X = D if seed is None else with_scores(D, random_scores(seed, D["names"], D["dates"], liq))
    out = np.empty((len(st), n + 1), np.float32)
    for j, t in enumerate(st):
        eq, _e, _t = sc.simulate(cut(X, t), p, 0, n + 1)
        out[j] = rets(eq[:n + 1], 0)
    return out


def pool(fn, items, **g):
    _G.clear()
    _G.update(g)
    with mp.get_context("fork").Pool() as pl:
        return pl.map(fn, items, chunksize=4)


def build(C, H, L, V, O, liquid, lock):
    S = sw.make_scores("lowvol", C, liquid)
    D = sc.prepare(C, H, L, V, O, S, liquid, lock)
    D["base_ok"] = liquid.values & ~lock.values & np.isfinite(D["C"])
    return D


# ============================================================
# الامتحان التاريخي
# ============================================================
def cagr(r):
    return (np.prod(1.0 + r, axis=-1) ** (245 / r.shape[-1]) - 1) * 100


def sharpe(r):
    return r.mean(axis=-1) / (r.std(axis=-1) + 1e-12) * 245 ** .5


def mdd(r):
    e = np.cumprod(1.0 + r)
    return float((e / np.maximum.accumulate(e) - 1).min() * 100)


def alpha(d, m):
    """فرق البوت عن متوسط العشوائي بعد شيل تأثير السوق: (سنوي %، t، بيتا). t بـNewey-West 20 يوم."""
    X = np.column_stack([np.ones(len(m)), m])
    XX = np.linalg.inv(X.T @ X)
    b = XX @ X.T @ d
    u = (d - X @ b)[:, None] * X
    M = u.T @ u
    for k in range(1, 21):
        G = u[k:].T @ u[:-k]
        M += (1 - k / 21) * (G + G.T)
    se = np.sqrt((XX @ M @ XX)[0, 0])
    return float(b[0] * 24500), float(b[0] / se), float(b[1])


def score(bot, R, mkt):
    c, s, C_, S_ = cagr(bot), sharpe(bot), cagr(R), sharpe(R)
    a, t, b = alpha(bot - R.mean(axis=0), mkt)
    n = len(C_)
    return dict(sessions=len(bot), bot=c, rnd=float(np.median(C_)), rnd10=float(np.percentile(C_, 10)), rnd90=float(np.percentile(C_, 90)),
                mkt=cagr(mkt), beat=float((C_ < c).mean() * 100), p=float((1 + (C_ >= c).sum()) / (n + 1)),
                sharpe=s, rnd_sharpe=float(np.median(S_)), beat_sharpe=float((S_ < s).mean() * 100),
                mdd=mdd(bot), rnd_mdd=float(np.median([mdd(x) for x in R])), alpha=a, alpha_t=t, beta=b)


def run_market(D, liq, p, n_rnd, periods):
    ok = np.isfinite(D["S"]).sum(axis=1) >= 30
    if not ok.any():
        return None, None, None
    t0 = int(np.argmax(ok))
    eq, _e, tr = sc.simulate(D, p, t0, len(D["dates"]))
    bot = rets(eq, t0)
    res = pool(_full, range(n_rnd), D=D, p=p, t0=t0, liq=liq)
    R = np.stack([x[0] for x in res]).astype(float)
    dts, mk = D["dates"][t0:], D["mkt"][t0:]
    out = {"trades": len(tr), "rnd_trades": float(np.median([x[1] for x in res])), "from": str(dts[0].date()), "to": str(dts[-1].date())}
    for name, a, b in periods:
        m = (dts >= a) & (dts < b)
        out[name] = score(bot[m], R[:, m], mk[m]) if m.sum() >= 245 else None
    return out, bot - R.mean(axis=0), t0


def fetch_market(market, suffixes):
    import requests
    import yfinance as yf
    r = requests.post(f"https://scanner.tradingview.com/{market}/scan", timeout=30, headers={"User-Agent": "Mozilla/5.0"},
                      json={"columns": ["name", "exchange"], "range": [0, 2000],
                            "filter": [{"left": "type", "operation": "equal", "right": "stock"}]})
    r.raise_for_status()
    names = [d["d"][0] + suffixes[d["d"][1]] for d in r.json()["data"] if d["d"][1] in suffixes]
    names = sorted(names, key=lambda x: zlib.crc32(x.encode()))[:MAX_TICKERS]     # عينة عشوائية ثابتة، مش الأكبر حجمًا
    raw = yf.download(names, period="max", interval="1d", auto_adjust=True, group_by="column", threads=8, progress=False)
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    raw = raw[~raw.index.duplicated(keep="last")]
    return {k: raw[k].dropna(axis=1, how="all") for k in ("Open", "High", "Low", "Close", "Volume")}, len(names)


def history(a):
    cfg = load("config.json")
    p = {**sc.DEFAULT, **cfg["params"]}
    n1, n2 = (40, 20) if a.quick else (1000, 300)
    end = Y("2100-01-01")
    t_ = time.time()
    if a.source == "yfinance":
        C, H, L, V, O, liquid, lock = sw.load_data(a)
        cuts = (Y("2012-01-01"), Y("2022-01-01"))
    else:
        C, H, L, V, O, liquid, lock = sw.load_data(a)
        k = len(C) // 3
        cuts = (C.index[k], C.index[2 * k])
    D = build(C, H, L, V, O, liquid, lock)
    eg, diff, t0 = run_market(D, liquid.values, p, n1, [("before", Y("1990-01-01"), cuts[0]), ("dev", cuts[0], cuts[1]), ("test", cuts[1], end)])
    print("مصر", json.dumps(eg, ensure_ascii=False, default=float), f"{time.time() - t_:.0f}s", flush=True)

    # معايرة السباق الحي: نفس السباق بيبدأ كل شهر قبل 2022
    dts, cps = D["dates"], cfg["checkpoints"]
    pre = dts[t0:] < cuts[1]
    beta = alpha(diff[pre], D["mkt"][t0:][pre])[2]
    n = max(cps)
    first = pd.Series(np.arange(len(dts)), index=dts).groupby([dts.year, dts.month]).first().values
    starts = [int(t) for t in first if t >= t0 and t + n < len(dts) and dts[t + n] < cuts[1]]
    res = pool(_starts, [None] + list(range(5000, 5000 + (20 if a.quick else 100))), D=D, p=p, liq=liquid.values, starts=starts, horizon=n)
    A = np.cumprod(1.0 + np.stack(res), axis=2)                     # (بوت + عشوائي، بدايات، أيام)
    M = np.stack([np.concatenate([[0.0], np.cumsum(D["mkt"][t + 1:t + n + 1])]) for t in starts])
    calib = {}
    for h in cps:
        X = (A[:, :, h] - 1) * 100
        gap = X - X[1:].mean(axis=0) - beta * M[:, h] * 100
        red, hi = float(np.percentile(gap[0], 5)), np.percentile(gap[1:], 90, axis=0)
        calib[h] = dict(red=red, bot_green=float((gap[0] > hi).mean() * 100), rnd_red=float((gap[1:] < red).mean() * 100),
                        bot_ahead=float((gap[0] > np.median(gap[1:], axis=0)).mean() * 100), bot_med=float(np.median(gap[0])), starts=len(starts))
    print("معايرة", round(beta, 3), json.dumps(calib, default=float), flush=True)

    mk = {}
    for key, (ar, suf, tov) in MARKETS.items():
        if a.source != "yfinance":
            break
        try:
            panel, asked = fetch_market(key, suf)
            C, H, L, V, O = bt.clean_panel(panel)
            _f, _m, _n, _noc, lock, liquid, _fl = bt.build_features(C, H, L, V, O, tov)
            Dm = build(C, H, L, V, O, liquid, lock)
            r, _d, _t = run_market(Dm, liquid.values, p, n2, [("all", Y("1990-01-01"), end)])
            mk[key] = dict(name=ar, asked=asked, stocks=C.shape[1], **(r or {}))
        except Exception as e:  # noqa: BLE001
            mk[key] = dict(name=ar, error=f"{type(e).__name__}: {str(e)[:200]}")
        print(ar, json.dumps(mk[key], ensure_ascii=False, default=float), f"{time.time() - t_:.0f}s", flush=True)

    good = [x["all"] for x in mk.values() if x.get("all")]
    nd = NormalDist()
    comb = 1 - nd.cdf(sum(nd.inv_cdf(1 - x["p"]) for x in good) / len(good) ** .5) if good else None
    wins = sum(x["beat"] > 50 for x in good)
    ca = bool(eg["before"] and eg["before"]["beat"] >= 80)
    cb = bool(good and wins >= 4 and comb < .05)
    out = dict(made=f"{datetime.now(TZ):%Y-%m-%d %H:%M}", source=a.source, stocks=D["S"].shape[1], n_random=n1, n_random_markets=n2, egypt=eg,
               markets=mk, combined_p=comb, wins=wins, a_ok=ca, b_ok=cb, verdict="pass" if ca and cb else "half" if ca or cb else "fail",
               beta=beta, calib=calib)
    dump("history.json", out)
    print("الحكم:", out["verdict"], "أ", ca, "ب", cb, wins, comb)


# ============================================================
# السباق الحي
# ============================================================
def _race(seed):
    D, p, k, liq = _G["D"], _G["p"], _G["k"], _G["liq"]
    S = random_scores(seed, D["names"], D["dates"], liq)
    eq, _e, _t = sc.simulate(cut(with_scores(D, S), k), p, 0, len(D["dates"]) - k)
    return eq


def light(n, gap_bot, gaps, cps, calib):
    """اللون بيتحدد عند المحطات بس، وبيفضل ثابت لحد المحطة اللي بعدها."""
    done = [c for c in cps if c <= n]
    if not done:
        return "wait", None
    c = done[-1]
    g, G = gap_bot[c], gaps[:, c]
    if g < calib[str(c)]["red"]:
        return "red", c
    return ("green" if g > np.percentile(G, 90) else "early"), c


def daily(a):
    import egxdata
    now = datetime.now(TZ)
    C, H, L, V, O, liquid, lock = sw.load_data(a)
    if a.source == "yfinance":
        if not egxdata.session_closed(now):
            keep = C.index.date != now.date()
            C, H, L, V, O = (x[keep] for x in (C, H, L, V, O))
        C, H, L, V, O, note = egxdata.extend_panel(C, H, L, V, O, now)
        print(note or "")
        _f, _m, _n, _noc, lock, liquid, _fl = bt.build_features(C, H, L, V, O, a.min_turnover)
    print(line(update(C, H, L, V, O, liquid, lock, start=a.start)))


def update(C, H, L, V, O, liquid, lock, start=None, record=True):
    """بيحسب السباق من أول يوم لحد آخر جلسة، ويكتب race/live.json والصفحة. signals_report بينادي عليها كل يوم."""
    import egxdata
    cfg, hist = load("config.json"), load("history.json")
    p = {**sc.DEFAULT, **cfg["params"]}
    now = datetime.now(TZ)
    start = Y(start or cfg["start"])
    if start not in C.index:
        raise bt.BacktestError(f"جلسة بداية السباق {start.date()} مش في البيانات (آخر جلسة {C.index[-1].date()})")
    D = build(C, H, L, V, O, liquid, lock)
    s = int(C.index.get_loc(start))
    a0 = s - SMOOTH
    W = cut(D, a0)
    W["base_ok"] = D["base_ok"][a0:]
    T = len(W["dates"]) - SMOOTH
    bot, _e, trades = sc.simulate(cut(W, SMOOTH), p, 0, T)
    R = np.stack(pool(_race, range(cfg["n_random"]), D=W, p=p, k=SMOOTH, liq=liquid.values[a0:]))
    dts, mk = W["dates"][SMOOTH:], W["mkt"][SMOOTH:].copy()
    mk[0] = 0.0
    beta = hist["beta"]
    adj = beta * np.cumsum(mk) * 100
    x, X = (bot - 1) * 100, (R - 1) * 100
    gb, G = x - X.mean(axis=0) - adj, X - X.mean(axis=0) - adj
    state, cp = light(T - 1, gb, G, cfg["checkpoints"], hist["calib"])
    ix = egxdata.load_index()
    base = ix.get(str(start.date()))
    rows = [dict(d=str(d.date()), bot=round(float(x[i]), 3), med=round(float(np.median(X[:, i])), 3), lo=round(float(np.percentile(X[:, i], 10)), 3),
                 hi=round(float(np.percentile(X[:, i], 90)), 3), beat=round(float((X[:, i] < x[i]).mean() * 100 + (X[:, i] == x[i]).mean() * 50), 1),
                 gap=round(float(gb[i]), 3), egx30=round((ix[str(d.date())] / base - 1) * 100, 3) if base and str(d.date()) in ix else None)
            for i, d in enumerate(dts)]
    names = D["names"]
    held = [dict(name=str(names[t["i"]]).replace(".CA", ""), since=str(dts[t["et"]].date()), ret=round(t["ret"] * 100, 2)) for t in trades if t.get("open")]
    out = dict(updated=f"{now:%Y-%m-%d %H:%M}", sessions=T - 1, state=state, checkpoint=cp, n_random=len(R), beta=beta,
               closed=sum(not t.get("open") for t in trades), held=held, rows=rows)
    if record:
        dump("live.json", out)
        write_page(cfg, hist, out)
    return out


STATE_AR = {"wait": "لسه بدري", "early": "لسه مش محسوم", "green": "ماشي كويس", "red": "علامة وقوف"}


def line(live=None, cfg=None):
    """سطر واحد للرسالة اليومية."""
    live, cfg = live or load("live.json"), cfg or load("config.json")
    if not live or not live["rows"]:
        return ""
    r, n = live["rows"][-1], live["sessions"]
    nxt = next((c for c in cfg["checkpoints"] if c > n), None)
    return (f"🏁 السباق (من {live['rows'][0]['d']}، {n} جلسة): البوت {r['bot']:+.1f}% والعشوائي {r['med']:+.1f}%، "
            f"أحسن من {r['beat']:.0f}% من {live['n_random']} محفظة عشوائية. الحالة: {STATE_AR[live['state']]}"
            + (f"، المحطة الجاية بعد {nxt - n} جلسة." if nxt else "."))


def write_page(cfg, hist, live):
    with open(os.path.join(HERE, "race_page.html"), encoding="utf-8") as fh:
        t = fh.read()
    data = json.dumps(dict(cfg=cfg, hist=hist, live=live, lab=load("lab.json")), ensure_ascii=False, default=float).replace("<", "\\u003c")
    with open(os.path.join(RACE, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(t.replace("/*DATA*/null", data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["history", "daily"])
    ap.add_argument("--source", default="yfinance")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--start")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    {"history": history, "daily": daily}[a.cmd](a)


if __name__ == "__main__":
    main()
