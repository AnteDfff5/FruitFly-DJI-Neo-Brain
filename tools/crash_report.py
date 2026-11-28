"""Why does it crash? Sort the crash reports of forest test flights into causes.

    python tools/crash_report.py results/simtest_forest_*.json

For every crash it looks at the 3 s before it: where the obstacle it hit was relative to the camera
(in view or beside/behind), whether the eyes and the obstacle neurons noticed it, and what the drone
was doing (exploring, following the fruit, escaping).
"""
import glob
import json
import math
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OBS = np.loadtxt(os.path.join(HERE, "..", "webots", "worlds", "forest_obstacles.csv"), delimiter=",")
HALF_FOV = math.radians(82.6 / 2)


def kind(r):
    return "sapling" if r < 0.1 else "bush" if r > 0.4 else "tree"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def analyse(rep):
    c = rep["crash"]
    p = np.array(c["contact"][:2])
    d = np.hypot(OBS[:, 0] - p[0], OBS[:, 1] - p[1]) - OBS[:, 2]
    ox, oy, orad = OBS[int(np.argmin(d))]
    rows = []
    for b in rep["before"]:
        px, py, pz = b["pos"]
        dist = math.hypot(ox - px, oy - py) - orad
        bearing = wrap(math.atan2(oy - py, ox - px) - b["yaw"])          # + = obstacle to the left
        half = math.asin(min(1.0, orad / max(orad + 0.05, dist + orad)))  # its angular half-width
        in_view = abs(bearing) - half < HALF_FOV
        side = "L" if bearing > 0 else "R"
        lp = b["inp"].get(f"LPLC1_{side}", 0.0)
        dn = b["out"][f"DNp06_{side}"] + 0.5 * b["out"][f"DNp04_{side}"]
        dn_other = b["out"][f"DNp06_{'R' if side == 'L' else 'L'}"] + 0.5 * b["out"][f"DNp04_{'R' if side == 'L' else 'L'}"]
        turn = b["cmd"][3]                                              # + = right
        turning_away = (turn > 5) if side == "L" else (turn < -5)
        rows.append(dict(t=b["t"], dist=dist, bearing=math.degrees(bearing), in_view=in_view, lplc1=lp, dn=dn,
                         dn_other=dn_other, turn=turn, away=turning_away, fwd=b["cmd"][0], right=b["cmd"][1],
                         state=b["state"], follow=b["follow"], eyes=b.get("eyes"), z=pz))
    if not rows:
        return None
    last = rows[-1]
    recent = [r for r in rows if r["t"] >= last["t"] - 1.0]
    view2 = [r for r in rows if r["t"] >= last["t"] - 2.0]
    seen = [r for r in view2 if r["in_view"]]
    noticed = [r for r in seen if r["lplc1"] > 8 or r["dn"] > 40]
    if any(r["state"] == "ESCAPE" for r in recent):
        cause = "during an escape"
    elif any(r["follow"] for r in recent):
        cause = "while following the fruit"
    elif not seen:
        cause = "never in view (beside/behind)"
    elif not noticed:
        cause = "in view, not noticed"
    elif sum(r["away"] for r in recent) < len(recent) / 2:
        cause = "noticed, did not turn away"
    else:
        cause = "noticed, turned away too late"
    # what was the motion into the obstacle at the end
    motion = "sideways" if abs(last["right"]) > 0.2 else "backwards" if last["fwd"] < -0.1 else "turning" if abs(last["turn"]) > 30 else "forward"
    return dict(cause=cause, kind=kind(orad), radius=round(float(orad), 2), height=round(c["contact"][2], 2),
                bearing_at_crash=round(last["bearing"]), in_view_s=round(len(seen) * 0.05, 2),
                noticed_s=round(len(noticed) * 0.05, 2), motion=motion, fwd=last["fwd"], turn=round(last["turn"]),
                min_dist_seen=round(min([r["dist"] for r in seen], default=99), 2))


def main(files):
    allc = []
    flights = 0
    minutes = 0.0
    for f in files:
        r = json.load(open(f))
        flights += 1
        minutes += r["flight_minutes"]
        for rep in r.get("crash_reports", []):
            a = analyse(rep)
            if a:
                a["file"] = os.path.basename(f)
                allc.append(a)
    print(f"{len(allc)} crashes in {flights} flights, {minutes:.1f} flight minutes ({10 * len(allc) / max(minutes, 1e-9):.1f} per 10 min)\n")
    for name, n in Counter(a["cause"] for a in allc).most_common():
        print(f"  {n:3d}  {name}")
    print("\n  what it hit:", dict(Counter(a["kind"] for a in allc)))
    print("  moving:     ", dict(Counter(a["motion"] for a in allc)))
    print("\nper crash:")
    for a in allc:
        print(f"  {a['file'][-22:]:22s} {a['cause']:30s} {a['kind']:7s} r={a['radius']:.2f} at {a['bearing_at_crash']:+4d} deg, "
              f"in view {a['in_view_s']:.2f}s, noticed {a['noticed_s']:.2f}s, last cmd fwd {a['fwd']:+.2f} turn {a['turn']:+4d}, {a['motion']}")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "..", "results", "simtest_forest_*.json"))))
