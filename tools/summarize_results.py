"""Turn results/simtest_*.json into a markdown table (mean over seeds, min-max in brackets).

    python tools/summarize_results.py [results_dir]
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

COLS = [  # (label, function of one run)
    ("runs", None),
    ("flight min", lambda r: r["flight_minutes"]),
    ("crashes / 10 min", lambda r: r["crashes_per_10min"]),
    ("explored m2", lambda r: r.get("explored_m2")),
    ("distance flown m", lambda r: r.get("path_m")),
    ("moving %", lambda r: r.get("moving_pct")),
    ("swats dodged %", lambda r: 100 * r["swats_dodged"] / r["swats"] if r["swats"] else None),
    ("fruit reached %", lambda r: 100 * r["fruit_reached_1m5"] / r["fruit_shown"] if r["fruit_shown"] else None),
    ("escapes / min", lambda r: r["escapes"] / max(r["flight_minutes"], 1e-9)),
    ("home error m", lambda r: r["home_error_m"]),
]
NAMES = {"brain": "fly brain (MCNS)", "shuffled": "same neurons, wiring shuffled", "reflex": "no brain (reflex rules)"}


def main(d="results"):
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(d, "simtest_*.json"))):
        r = json.load(open(f))
        ctrl = r["control"] + ("" if r.get("lesion", "none") == "none" else f" | lesion {r['lesion']}")
        key = (r.get("world", "?").replace(".wbt", ""), ctrl, r.get("self_landing", True))
        groups[key].append(r)
    print("| world | controller | " + " | ".join(c for c, _ in COLS) + " |")
    print("|---|---|" + "---|" * len(COLS))
    for (world, ctrl, landing), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], not kv[0][2] is False, ["brain", "shuffled", "reflex"].index(kv[0][1]) if kv[0][1] in NAMES else 9, kv[0][1])):
        cells = []
        for label, fn in COLS:
            if fn is None:
                cells.append(str(len(rs)))
                continue
            v = [fn(r) for r in rs]
            v = [x for x in v if x is not None]
            if not v:
                cells.append("-")
            elif len(v) == 1:
                cells.append(f"{v[0]:.1f}" if v[0] < 10 else f"{v[0]:.0f}")
            else:
                m = np.mean(v)
                fmt = (lambda x: f"{x:.1f}") if m < 10 else (lambda x: f"{x:.0f}")
                cells.append(f"{fmt(m)} ({fmt(min(v))}-{fmt(max(v))})")
        base, _, les = ctrl.partition(" | ")
        name = NAMES.get(base, base) + (f", {les}" if les else "") + ("" if landing is False else ", lands by itself")
        print(f"| {world} | {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
