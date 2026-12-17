#!/usr/bin/env python3
"""قبل أي commit من GitHub Actions: أي ملف JSON اتغير ومش سليم (أو فيه علامات conflict) يرجع لنسخة HEAD.

ده بيمنع إن ملف حالة بايظ يتعمله commit (زي signals/account.json يوم 16 ديسمبر، اللي بعده الحساب التجريبي
اتفتح من الأول وضاع تاريخه). الاستخدام: python ci_state_guard.py [مجلدات/ملفات...]  (الافتراضي: الريبو كله)."""
import json
import subprocess
import sys

MARK = ("<<<<<<< ", ">>>>>>> ")


def changed(paths):
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *paths],
                       capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        f = line[3:].strip().strip('"')
        if " -> " in f:
            f = f.split(" -> ", 1)[1]
        if f.endswith(".json"):
            out.append((line[:2], f))
    return out


def bad(f):
    try:
        with open(f, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None                       # اتمسح: مش شغلنا
    if any(m in text for m in MARK):
        return "conflict markers"
    try:
        json.loads(text)
    except ValueError as e:
        return f"invalid JSON: {e}"
    return None


def main():
    paths = sys.argv[1:] or ["."]
    fixed = 0
    for st, f in changed(paths):
        why = bad(f)
        if not why:
            continue
        fixed += 1
        if "?" in st:                    # ملف جديد بايظ: نشيله من الـcommit
            subprocess.run(["git", "rm", "-q", "--cached", "--ignore-unmatch", f])
            print(f"::warning::{f}: {why} - new file left out of the commit")
            continue
        subprocess.run(["git", "checkout", "-q", "HEAD", "--", f])
        print(f"::warning::{f}: {why} - restored from HEAD so a broken state file isn't committed")
    print(f"[guard] {fixed} broken JSON file(s) fixed" if fixed else "[guard] state files OK")


if __name__ == "__main__":
    main()
