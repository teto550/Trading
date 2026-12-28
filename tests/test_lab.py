"""النسخة التجريبية: P/B من الماضي بس، نفس البوت لو الوزن صفر، مفيش مستقبل بيتسرب، ومبتلمسش ملفات البوت."""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["RACE_DIR"] = tempfile.mkdtemp()
sys.path[:0] = [os.path.join(ROOT, "backtest"), ROOT]
import backtest as bt  # noqa: E402
import backtest_horizons as bh  # noqa: E402
import lab  # noqa: E402
import race  # noqa: E402

for f in ("config.json", "history.json", "lab_config.json"):
    with open(os.path.join(ROOT, "race", f), encoding="utf-8") as fh:
        x = json.load(fh)
    if "n_random" in x and f == "config.json":
        x["n_random"] = 20
    if f == "lab_config.json":
        x["n_placebo"] = 30
        CFG = x
    race.dump(f, x)

C, H, L, V, O = (x.iloc[-600:] for x in bt.clean_panel(bh.make_synthetic_h(False)))
names, d0 = list(C.columns), C.index[300]
FD = tempfile.mkdtemp()
rng = np.random.default_rng(0)


def snap(day, vals):
    with open(os.path.join(FD, f"{day.date()}.json"), "w") as fh:
        json.dump({n.replace(".CA", ""): [1, None, None, None, v] for n, v in zip(names, vals)}, fh)


v1 = [None if i % 10 == 0 else float(x) for i, x in enumerate(rng.uniform(.3, 9, len(names)))]
snap(C.index[280], v1)
pb = lab.load_pb(names, C.index[270:300], FD)
assert np.isnan(pb[:10]).all() and pb[10][1] == v1[1] and np.isnan(pb[10][0]), "لقطة P/B اتستخدمت قبل تاريخها"


def run(n, **kw):
    X = [x.iloc[:n] for x in (C, H, L, V, O)]
    _f, _m, _n, _o, lock, liquid, _fl = bt.build_features(*X, 1e6)
    return lab.update(*X, liquid, lock, start=str(d0.date()), folder=FD, **kw)


# لقطة وأسعار جديدة في المستقبل مبتغيرش اللي فات
a = run(371)
snap(C.index[380], list(rng.uniform(.3, 9, len(names))))
b = run(561)
assert a["sessions"] == 70 and a["rows"] == b["rows"][:71]
assert a["checkpoint"] == 60 and b["checkpoint"] == 245
assert a["rows"][0]["lab"] == 0 and a["rows"][-1]["lab"] != a["rows"][-1]["bot"]
assert run(301)["state"] == "wait" and "أول تنفيذ" in lab.line(run(301)) and "لسه بدري" in lab.line(run(311))

# البوت جوه التجربة = البوت جوه السباق لو بدأوا نفس اليوم، والوزن صفر = البوت
X = [x.iloc[:371] for x in (C, H, L, V, O)]
_f, _m, _n, _o, lock, liquid, _fl = bt.build_features(*X, 1e6)
r = race.update(*X, liquid, lock, start=str(d0.date()))
assert [x["bot"] for x in r["rows"]] == [x["bot"] for x in a["rows"]]
race.dump("lab_config.json", dict(CFG, weight=0.0))
z = run(371, record=False)
assert all(x["bot"] == x["lab"] for x in z["rows"])

# الترتيب: من غير P/B = النص، والأرخص أعلى
S = np.array([[.2, .4, .6, .8, np.nan]])
q = lab.blend(S, -np.array([[5., 1., np.nan, 9., 1.]]), 1.0)
assert q[0, 1] == 1 and np.isnan(q[0, 4]) and q[0, 3] < q[0, 2] < q[0, 1]

# الحكم
c = dict(checkpoints=[2, 4], max_extra_drawdown=3.0)
P = np.tile(np.linspace(.9, 1.1, 101)[:, None], (1, 6))
bot, up, dn = np.ones(6), np.array([1, 1, 1.2, 1.2, 1.2, 1.2]), np.array([1, 1, .8, .8, .8, .8])
assert lab.verdict(up[:2], bot[:2], P, c) == ("wait", None)
assert lab.verdict(up, bot, P, c) == ("green", 4) and lab.verdict(dn, bot, P, c) == ("red", 4)
assert lab.verdict(np.array([1, .9, 1.2, 1.2, 1.2, 1.2]), bot, P, c)[0] == "early", "هبوط أسوأ مينفعش يبقى أخضر"
assert lab.verdict(bot, bot, P, c)[0] == "early"
html = open(os.path.join(os.environ["RACE_DIR"], "index.html"), encoding="utf-8").read()
assert '"lab": {' in html
print("OK", os.environ["RACE_DIR"])
