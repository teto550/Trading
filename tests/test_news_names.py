"""«مباشر» اسم موقع مش شركة: خبر سعودي منه ميتحسبش على أسهم مصر."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backtest"))
import news as nw  # noqa: E402

names = nw._load_names()
bad = "تاسي يتراجع والسوق يربح 53 مليار ريال.. كيف حدث ذلك؟ - مباشر"
hit = [t for t, nm in names.items() if nw.relevant(bad, t, nm)]
assert not hit, hit
assert not [t for t, nm in names.items() if (nm.get("ar") or "") == "مباشر" or "سعر سهم" in (nm.get("ar") or "")]
assert nw.clean_ar("سعر سهم مصر للأسمنت") == "مصر للأسمنت"
assert nw.relevant("أرباح مصر للألومنيوم ترتفع 20%", "EGAL", names["EGAL"])
assert nw.relevant("سيناء للأسمنت توقع عقدًا جديدًا", "SCEM", names["SCEM"])
assert nw.relevant("«فوري» تعلن نتائج الربع الثالث", "FWRY", names["FWRY"])
assert not nw.relevant("الرئيس يوجه بتنفيذ فوري للقرار", "FWRY", names["FWRY"])
print("news names OK")
