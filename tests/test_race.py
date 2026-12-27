"""السباق ضد المحافظ العشوائية: العشوائي ثابت، والسباق مبيتأثرش بالمستقبل، والألوان بتتحدد عند المحطات بس."""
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
import race  # noqa: E402

for f in ("config.json", "history.json"):
    with open(os.path.join(ROOT, "race", f), encoding="utf-8") as fh:
        x = json.load(fh)
    if f == "config.json":
        x["n_random"] = 30
    race.dump(f, x)

C, H, L, V, O = bt.clean_panel(bh.make_synthetic_h(False))
C, H, L, V, O = (x.iloc[-500:] for x in (C, H, L, V, O))


def run(n, k=None):
    k = k or C.shape[1]
    X = [x.iloc[:n, :k] for x in (C, H, L, V, O)]
    _f, _m, _n, _o, lock, liquid, _fl = bt.build_features(*X, 1e6)
    return race.update(*X, liquid, lock, start=str(C.index[300].date()))


# رقم السهم العشوائي ثابت حتى لو أيام أو أسهم زادت
a = race.noise(3, ["A", "B"], C.index[:50])
b = race.noise(3, ["Z", "B", "A"], C.index[:80])
assert np.array_equal(a[:, 0], b[:50, 2]) and np.array_equal(a[:, 1], b[:50, 1])

# سباق لحد يوم 340 = أول 40 جلسة من سباق لحد يوم 430 (مفيش مستقبل بيتسرب)
s1, s2 = run(341), run(431)
assert s1["sessions"] == 40 and s1["rows"] == s2["rows"][:41]
assert s1["rows"][0]["bot"] == 0 and s1["rows"][-1]["bot"] != 0
assert s1["checkpoint"] == 40 and s2["checkpoint"] == 120
assert run(301)["state"] == "wait" and "لسه بدري" in race.line()

# الألوان
cal = {"20": {"red": -5}, "40": {"red": -5}}
G = np.tile(np.linspace(-10, 10, 101)[:, None], (1, 50))
g = np.zeros(50)
assert race.light(19, g - 50, G, [20, 40], cal) == ("wait", None)
assert race.light(25, g - 6, G, [20, 40], cal) == ("red", 20)
g2 = g.copy(); g2[40] = 9
assert race.light(39, g2, G, [20, 40], cal) == ("early", 20)
assert race.light(45, g2, G, [20, 40], cal) == ("green", 40)
run(431)
assert "/*DATA*/null" not in open(os.path.join(os.environ["RACE_DIR"], "index.html"), encoding="utf-8").read()
print("OK", os.environ["RACE_DIR"])
