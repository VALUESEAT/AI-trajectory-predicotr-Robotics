"""Score a pointing log (standard library only).

  python check_log.py <log.csv> [--lead 0.3] [--skip 10]

--lead: compare the head with the aircraft's position this many seconds AHEAD of each row.
        Use 0 for pid_only (the head aims at now), 0.3 for ai (the head aims at where the aircraft will be).
--skip: ignore the first SKIP seconds (the head turns onto the aircraft at the start).
Prints RMS and max pointing error in degrees.
"""
import argparse
import bisect
import csv
import math


def unit(az, el):
    return (math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el))


def angle(u, v):
    dot = sum(a * b for a, b in zip(u, v))
    n = math.sqrt(sum(a * a for a in u)) * math.sqrt(sum(b * b for b in v))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / n))))


def score(path, lead=0.0, skip=10.0):
    rows = list(csv.DictReader(open(path)))
    t = [float(r["t"]) for r in rows]
    t0 = t[0]
    t = [x - t0 for x in t]
    true = [unit(math.radians(float(r["az_true"])), math.radians(float(r["el_true"]))) for r in rows]
    point = [unit(math.radians(float(r["az_pointing"])), math.radians(float(r["el_pointing"]))) for r in rows]
    errs = []
    for i in range(len(rows)):
        if t[i] < skip:
            continue
        tf = t[i] + lead
        if tf > t[-1]:
            break
        j = min(max(bisect.bisect_right(t, tf) - 1, 0), len(t) - 2)
        w = (tf - t[j]) / (t[j + 1] - t[j]) if t[j + 1] > t[j] else 0.0
        target = [(1 - w) * a + w * b for a, b in zip(true[j], true[j + 1])]
        errs.append(angle(point[i], target))
    rms = math.sqrt(sum(e * e for e in errs) / max(1, len(errs)))
    return rms, max(errs, default=0.0), len(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--lead", type=float, default=0.0)
    ap.add_argument("--skip", type=float, default=10.0)
    a = ap.parse_args()
    rms, mx, n = score(a.log, a.lead, a.skip)
    print(f"{n} scored rows (lead {a.lead} s, skip {a.skip} s): RMS {rms:.3f} deg, max {mx:.3f} deg")


if __name__ == "__main__":
    main()
