"""Top-down map of a simulator test flight: trees, the path, crashes, escapes, fruit.

    python tools/plot_flight.py results/simtest_forest_brain_nolanding_seed0.json [out.png]
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main(path, out=None):
    r = json.load(open(path))
    tr = r.get("trace") or []
    S, R = 16, 24                       # pixels per metre, map half-size in metres
    img = np.full((2 * R * S, 2 * R * S, 3), 245, np.uint8)
    to = lambda x, y: (int((x + R) * S), int((R - y) * S))
    for g in range(-R, R + 1, 5):
        cv2.line(img, to(g, -R), to(g, R), (225, 225, 225), 1)
        cv2.line(img, to(-R, g), to(R, g), (225, 225, 225), 1)
    obs_file = os.path.join(HERE, "..", "webots", "worlds", "forest_obstacles.csv")
    if "forest" in r.get("world", "") and os.path.exists(obs_file):
        for x, y, rad in np.loadtxt(obs_file, delimiter=","):
            cv2.circle(img, to(x, y), max(2, int(rad * S)), (40, 90, 40), -1)
    cv2.circle(img, to(0, 0), int(r.get("leash", 20) * S) if "leash" in r else 20 * S, (200, 200, 255), 1)
    col = {"F": (200, 120, 30), "E": (0, 0, 220), "L": (150, 150, 150), "G": (150, 150, 150), "T": (150, 150, 150)}
    for a, b in zip(tr, tr[1:]):
        if np.hypot(b[0] - a[0], b[1] - a[1]) < 2.0:       # skip jumps (reset after a crash)
            cv2.line(img, to(a[0], a[1]), to(b[0], b[1]), col.get(b[3], (200, 120, 30)), 2)
    for p in tr:
        if "fruit" in p[4]:
            cv2.circle(img, to(p[0], p[1]), 6, (0, 0, 255), 2)
        if "land_fly" in p[4]:
            cv2.drawMarker(img, to(p[0], p[1]), (120, 60, 160), cv2.MARKER_TRIANGLE_DOWN, 14, 2)
    for c in r.get("crash_log", []):
        cv2.drawMarker(img, to(*c["pos"][:2]), (0, 0, 0), cv2.MARKER_TILTED_CROSS, 16, 3)
    cv2.drawMarker(img, to(0, 0), (0, 160, 0), cv2.MARKER_STAR, 18, 2)
    txt = [f"{r.get('world', '')}  control: {r['control']}  {r['flight_minutes']} min flying",
           f"explored {r.get('explored_m2', '?')} m2, flown {r.get('path_m', '?')} m, crashes {r['crashes']} (X)",
           f"swats dodged {r['swats_dodged']}/{r['swats']}, fruit reached {r['fruit_reached_1m5']}/{r['fruit_shown']} (o = fruit seen)",
           "blue = flying, red = escaping, star = home"]
    for i, t in enumerate(txt):
        cv2.putText(img, t, (10, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    out = out or path.replace(".json", ".png")
    cv2.imwrite(out, img)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
