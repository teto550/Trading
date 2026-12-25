"""حساب الظل: نسخة من الأساسي + بيع عند -12%، ومبيلمسش الأساسي."""
import copy
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backtest"))
import paper_account as pa  # noqa: E402
import shadow as shd  # noqa: E402
import signals_report as sr  # noqa: E402
import swing_core as sc  # noqa: E402

pa.FILE = os.path.join(tempfile.mkdtemp(), "account.json")
days = pd.bdate_range("2026-01-01", periods=140)
rng = np.random.default_rng(1)
P = pd.DataFrame(np.exp(np.cumsum(rng.normal(0.001, .012, (140, 40)), axis=0)) * 20, index=days, columns=[f"S{i}.CA" for i in range(40)])
P.iloc[126:, 0] = P.iloc[125, 0] * np.linspace(.97, .80, 14)      # S0 بينزل بهدوء تحت -12%
liq = pd.DataFrame(True, index=days, columns=P.columns)
S = np.tile(np.linspace(.99, .01, 40), (140, 1))
p = dict(sc.DEFAULT, q_in=.9, q_out=0, trail_k=20, max_hold=99, regime=0, trend50=False, real_cost=True, live_extra=0.0, intraday_stop=False)


def D_at(t):
    X = P.iloc[:t]
    return sc.prepare(X, X * 1.005, X * .995, X * 0 + 1, X, S[:t], liq.iloc[:t], ~liq.iloc[:t])


m = pa.new(.0015, "")
pa.save(m)
for t in range(121, 141):
    D = D_at(t)
    acc = sr.run_account(D, p, {})[0]
    pa.save(acc)
    before = copy.deepcopy(acc)
    c = shd.update(sr.run_account, D, p, {}, acc)
    assert acc == before and pa.load() == before, "الأساسي اتغير"
    if t == 121:
        assert c["main"] == c["shadow"]
    c2 = shd.update(sr.run_account, D, p, {}, acc)            # تشغيل مرتين لنفس القفلة = نفس النتيجة
    assert c2 == c
f = pa.FILE
pa.FILE = shd.path()
sh = pa.load()
pa.FILE = f
caps = [h for h in sh["history"] if h.get("why") == "cap"]
assert [h["name"] for h in caps] == ["S0"] and caps[0]["pnl_pct"] < -12, caps
assert "S0" in acc["pos"], "الأساسي مفروض لسه ماسكه"
assert not c["ok"] and "لسه بدري" in shd.lines(c)[-1]
print("\n".join(shd.lines(c)))
print("shadow tests OK")
