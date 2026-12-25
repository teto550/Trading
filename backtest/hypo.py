#!/usr/bin/env python3
"""
اختبار فرضيات مكتوبة قبل ما نشوف النتيجة (pre-registered). مبيغيرش أي حاجة في التشغيل الحي.

الأساس = إعداد البوت الحي (swing_live.json). كل فرضية بتغير حاجة واحدة بس.
شروط القبول (مكتوبة 25/12/2026 قبل التشغيل):
  1) على 2012-2021: Sharpe أعلى من الأساس بـ0.10 على الأقل.
  2) Sharpe أعلى من الأساس في النصين لوحدهم (2012-2016 و2017-2021).
  3) أقصى هبوط مش أسوأ من الأساس بأكتر من 3 نقاط.
  4) الجيران (القيم القريبة لنفس الفكرة) كمان أحسن من الأساس على 2012-2021.
  5) بعد كده بس بنبص على 2022+: Sharpe وأقصى هبوط مش أسوأ من الأساس (سماح 0.10 و3 نقاط).
  2022+ اتشافت قبل كده في أبحاث تانية، فهي تأكيد ضعيف مش دليل. الدليل = الحساب التجريبي من هنا ورايح.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import backtest as bt  # noqa: E402
import swing as sw  # noqa: E402
import swing_core as sc  # noqa: E402

END = pd.Timestamp("2100-01-01")
Y = pd.Timestamp


def mom_scores(C, liquid, skip=21, look=252):
    r = (C / C.shift(1) - 1).where(lambda x: x.abs() <= 0.25)
    P = np.exp(np.log1p(r.fillna(0)).cumsum()).where(C.notna())
    return (P.shift(skip) / P.shift(look) - 1).where(liquid).rank(axis=1, pct=True).values


def mix(A, B, w=0.5):
    S = np.where(np.isfinite(A) & np.isfinite(B), (1 - w) * A + w * B, np.nan)
    return pd.DataFrame(S).rank(axis=1, pct=True).values


def boot(d, n=2000, block=20, seed=7):
    """احتمال إن الفرق اليومي عن الأساس يطلع <= 0 (block bootstrap)."""
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    k = max(1, len(d) // block)
    st = rng.integers(0, max(1, len(d) - block), size=(n, k))
    m = np.array([np.concatenate([d[s:s + block] for s in row]).mean() for row in st])
    return float((m <= 0).mean())


_G = None


def _draw(k):
    D, live, first, T, HY, (d0, d1) = _G
    any_d = next(iter(D.values()))
    keep = np.random.default_rng(1000 + k).random(len(any_d["names"])) >= 0.10
    cut = {n: dict(d, order=[o[keep[o]] for o in d["order"]]) for n, d in D.items()}
    row = []
    for kk, ch in [("lv", {})] + [v[0] for v in HY.values()]:
        eq, ex, tr = sc.simulate(cut[kk], {**sc.DEFAULT, **live, **ch}, first, T)
        x, y = sc.metrics(cut[kk], eq, ex, tr, d0, d1), sc.metrics(cut[kk], eq, ex, tr, d1, END)
        row.append((x["sharpe"], x["mdd"], y["sharpe"]))
    return row


def investable(D, a, b, cost):
    """مؤشر ممكن يتنفذ: شراء كل الأسهم السايلة بالتساوي، وإعادة توزين كل شهر بتكلفة حقيقية."""
    dts = D["dates"]
    w, e, out, last = None, 1.0, [], None
    for t in range(1, len(dts)):
        if not (a <= dts[t] < b):
            continue
        if w is not None:
            g = w * (1 + D["rc"][t])
            e *= g.sum()
            w = g / g.sum()
        if last != dts[t].month:
            last = dts[t].month
            ok = D["ok_in"][t]
            if ok.sum() >= 10:
                nw = ok / ok.sum()
                old = w if w is not None else np.zeros_like(nw)
                e *= 1 - float((np.abs(nw - old) * (cost + D["hs"][t])).sum())
                w = nw
        out.append(e)
    x = np.array(out)
    r = np.diff(x) / x[:-1]
    return dict(cagr=(x[-1] / x[0]) ** (245 / len(x)) * 100 - 100, sharpe=r.mean() * 245 / (r.std() * 245 ** .5),
                mdd=(x / np.maximum.accumulate(x) - 1).min() * 100)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="yfinance")
    ap.add_argument("--min-turnover", type=float, default=None)
    a = ap.parse_args()
    if a.min_turnover is None:
        a.min_turnover = sw_default_turnover()
    C, H, L, V, O, liquid, lock = sw.load_data(a)
    live = json.load(open(os.path.join(bt.RES_DIR, "swing_live.json"), encoding="utf-8"))["params"]
    LV = sw.alt_scores(C, liquid, "lowvol")
    M = mom_scores(C, liquid)
    secmap = json.load(open(sw.SECTORS_FILE, encoding="utf-8"))
    sec = np.array([secmap.get(c.replace(".CA", ""), {}).get("sector", "?") for c in C.columns])
    S = {"lv": LV, "m50": mix(LV, M, .5), "m35": mix(LV, M, .35), "m65": mix(LV, M, .65)}
    D = {k: dict(sc.prepare(C, H, L, V, O, s, liquid, lock), sec=sec) for k, s in S.items()}
    first = int(np.where(np.isfinite(LV).sum(axis=1) >= 30)[0][0])
    T = len(C)
    real = a.source == "yfinance"
    d0, dm, d1 = (Y("2012-01-01"), Y("2017-01-01"), Y("2022-01-01")) if real else (C.index[first], C.index[first + (T - first) // 3], C.index[first + (T - first) * 2 // 3])
    HY = {   # الاسم: (الأساسي، [الجيران])
        "زخم 12-1 مع التذبذب المنخفض": (("m50", {}), [("m35", {}), ("m65", {})]),
        "منع نص فرق السعر فوق 1%": (("lv", {"hs_cap": .010}), [("lv", {"hs_cap": .005}), ("lv", {"hs_cap": .015})]),
        "حد أقصى 2 من نفس القطاع": (("lv", {"sec_cap": 2}), [("lv", {"sec_cap": 1}), ("lv", {"sec_cap": 3})]),
        "حجم عكس تذبذب السهم": (("lv", {"size": "inv"}), []),
        "سقف خسارة 12% من الدخول": (("lv", {"loss_cap": .12}), [("lv", {"loss_cap": .10}), ("lv", {"loss_cap": .15})]),
        "كاش والسوق هابط": (("lv", {"def_mode": False}), []),
    }

    def go(k, ch):
        p = dict(sc.DEFAULT, **live, **ch) if not set(ch) & set(live) else {**sc.DEFAULT, **live, **ch}
        eq, ex, tr = sc.simulate(D[k], p, first, T)
        m = lambda x, y: sc.metrics(D[k], eq, ex, tr, x, y)  # noqa: E731
        r = pd.Series(eq, index=C.index).pct_change()
        return dict(dev=m(d0, d1), h1=m(d0, dm), h2=m(dm, d1), test=m(d1, END), r=r, tr=tr)

    base = go("lv", {})
    out = [f"# اختبار فرضيات مكتوبة قبل النتيجة - {pd.Timestamp.now().date()}", "",
           f"- {C.shape[1]} سهم، بيانات لحد {C.index[-1].date()}، تكلفة حقيقية. الأساس = الإعداد الحي.", "- الشروط مكتوبة في أول backtest/hypo.py", ""]
    H_ = ["| الفرضية | Sharpe تطوير | النص الأول | النص التاني | عائد | أقصى هبوط | صفقات | احتمال الصدفة | Sharpe 2022+ | عائد 2022+ | هبوط 2022+ | النتيجة |", "|" + "---|" * 12]

    def row(n, x, v, pv=""):
        a_, b_ = x["dev"], x["test"]
        return (f"| {n} | {a_['sharpe']:.2f} | {x['h1']['sharpe']:.2f} | {x['h2']['sharpe']:.2f} | {a_['cagr']:+.1f}% | {a_['mdd']:.1f}% | {a_['n']} | {pv} | "
                f"{b_['sharpe']:.2f} | {b_['cagr']:+.1f}% | {b_['mdd']:.1f}% | {v} |")
    out += H_ + [row("**الأساس (الحي)**", base, "")]
    wins = []
    res = {}
    devm = (C.index >= d0) & (C.index < d1)
    for n, ((k, ch), nb) in HY.items():
        x = go(k, ch)
        nbr = [go(kk, cc) for kk, cc in nb]
        B, A = base["dev"], x["dev"]
        c = [A["sharpe"] >= B["sharpe"] + .10,
             x["h1"]["sharpe"] > base["h1"]["sharpe"] and x["h2"]["sharpe"] > base["h2"]["sharpe"],
             A["mdd"] >= B["mdd"] - 3,
             all(z["dev"]["sharpe"] > B["sharpe"] for z in nbr)]
        conf = x["test"]["sharpe"] >= base["test"]["sharpe"] - .10 and x["test"]["mdd"] >= base["test"]["mdd"] - 3
        v = "✅ عدّت" if all(c) and conf else "❌ " + "، ".join(t for t, z in zip(["التحسن أقل من 0.10", "مش ثابتة في النصين", "الهبوط أسوأ", "الجيران مش أحسن"], c) if not z) if not all(c) else "❌ مأكدتش في 2022+"
        pv = f"{boot((x['r'] - base['r']).values[devm]):.0%}"
        out.append(row(n, x, v, pv))
        for (kk, cc), z in zip(nb, nbr):
            out.append(row(f"↳ جار {kk if kk != 'lv' else ''} {cc or ''}", z, ""))
        res[n] = dict(ok=bool(all(c) and conf), dev=A, test=x["test"], p=pv)
        if all(c) and conf:
            wins.append((k, ch, n))
    if len(wins) > 1:
        k = next((w[0] for w in wins if w[0] != "lv"), "lv")
        ch = {}
        [ch.update(w[1]) for w in wins]
        out.append(row("**كل اللي عدّى مع بعض**", go(k, ch), "للعلم"))
    out += ["", "## مؤشر ممكن يتنفذ فعلًا (كل الأسهم بالتساوي، توزين شهري، بتكلفة)", "", "| الفترة | البوت | المؤشر بتكلفة | المؤشر من غير تكلفة |", "|---|---|---|---|"]
    for n, x, y, w in (("2012-2021", d0, d1, "dev"), ("2022+", d1, END, "test")):
        i = investable(D["lv"], x, y, live["cost"])
        m = base[w]
        out.append(f"| {n} | {m['cagr']:+.1f}% / Sharpe {m['sharpe']:.2f} / {m['mdd']:.0f}% | {i['cagr']:+.1f}% / Sharpe {i['sharpe']:.2f} / {i['mdd']:.0f}% | {m['mkt_cagr']:+.1f}% / {m['mkt_mdd']:.0f}% |")
    # المرحلة التانية (اتكتبت بعد الأولى وقبل تشغيلها): 100 مرة، كل مرة بنشيل 10% عشوائي من الأسهم.
    # تعدّي لو: أحسن من الأساس (Sharpe) في 80%+ من المرات على 2012-2021، ومتوسط الفرق 0.10+، وعلى 2022+ مش أسوأ من -0.05.
    global _G
    _G = (D, live, first, T, HY, (d0, d1))
    import multiprocessing as mp
    with mp.get_context("fork").Pool() as pool:
        R = np.array(pool.map(_draw, range(100)))          # (100, فرضيات+1, [تطوير، هبوط، اختبار])
    out += ["", "## ثبات النتيجة: 100 مرة بشيل 10% من الأسهم عشوائي", "",
            f"- الأساس نفسه: Sharpe تطوير من {np.percentile(R[:, 0, 0], 5):.2f} لـ {np.percentile(R[:, 0, 0], 95):.2f}، و2022+ من {np.percentile(R[:, 0, 2], 5):.2f} لـ {np.percentile(R[:, 0, 2], 95):.2f}", "",
            "| الفرضية | أحسن من الأساس (تطوير) | وسيط الفرق | وسيط فرق الهبوط | أحسن (2022+) | وسيط الفرق 2022+ | النتيجة |", "|" + "---|" * 7]
    for j, n in enumerate(HY, 1):
        d = R[:, j] - R[:, 0]
        w, md, wt, mt_ = (d[:, 0] > 0).mean(), np.median(d[:, 0]), (d[:, 2] > 0).mean(), np.median(d[:, 2])
        ok2 = w >= .8 and md >= .10 and mt_ >= -.05
        res[n]["robust"] = dict(win_dev=w, med_dev=md, win_test=wt, med_test=mt_, ok=bool(ok2))
        out.append(f"| {n} | {w:.0%} | {md:+.2f} | {np.median(d[:, 1]):+.1f} | {wt:.0%} | {mt_:+.2f} | {'✅' if ok2 else '❌'} |")
    out += ["", "## اختبار تنفيذ قاسي (نفس القواعد، تنفيذ أسوأ)", "", "| السيناريو | القاعدة | عائد 2012-2021 | Sharpe | هبوط | عائد 2022+ | Sharpe | هبوط |", "|" + "---|" * 8]
    HARD = {"العادي": {}, "البيع يتأجل لو فتح نازل 9%+": {"lock_dn": .09}, "انزلاق زيادة 0.5%": {"cost": live["cost"] + .005},
            "انزلاق زيادة 1%": {"cost": live["cost"] + .01}, "تنفيذ متأخر لآخر الجلسة": {"exec_close": True},
            "كله مع بعض (1%)": {"lock_dn": .09, "cost": live["cost"] + .01, "exec_close": True}}
    for n, ch in HARD.items():
        for lab, cap in (("الأساسي", {}), ("+ بيع 12%", {"loss_cap": .12})):
            z = go("lv", {**ch, **cap})
            u, v = z["dev"], z["test"]
            out.append(f"| {n} | {lab} | {u['cagr']:+.1f}% | {u['sharpe']:.2f} | {u['mdd']:.1f}% | {v['cagr']:+.1f}% | {v['sharpe']:.2f} | {v['mdd']:.1f}% |")
    st = [t["ret"] for t in base["tr"] if t["why"] == "stop"]
    out += ["", f"- الوقف في الأساس: {len(st)} مرة، الوسيط {np.median(st) * 100:+.1f}%، أسوأ {np.min(st) * 100:+.1f}%، أسوأ من -15%: {sum(z < -.15 for z in st)}" if st else ""]
    ex_ = pd.Series([t["ret"] for t in base["tr"] if C.index[t["et"]] >= d1])
    if len(ex_):
        out.append(f"- 2022+: أحسن 5 صفقات عملوا {ex_.nlargest(5).sum() / ex_.sum():.0%} من مجموع المكسب")
    txt = "\n".join(out)
    print(txt)
    if real:
        open(os.path.join(bt.RES_DIR, "report_hypo_latest.md"), "w", encoding="utf-8").write(txt + "\n")
        json.dump(res, open(os.path.join(bt.RES_DIR, "hypo_latest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)


def sw_default_turnover():
    import inspect
    import re
    m = re.search(r'min[-_]turnover"[^)]*default=([^,)]+)', inspect.getsource(sw.main))
    return float(eval(m.group(1), {"bt": bt})) if m else 1e6


if __name__ == "__main__":
    main()
