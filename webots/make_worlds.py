"""Generate webots/worlds/forest.wbt and house.wbt (already in the repo; rerun only to change them).

    python webots/make_worlds.py [path/to/webots]

forest: ~70 trees with textured trunks (collision = trunk), crowns above 3.2 m, bushes, thin saplings.
house:  the Webots sample apartment (Apache-2.0, Cyberbotics) with its robots replaced by the drone.
Both get the drone (extern controller = flyfly), a red ball "FRUIT" and a "SWATTER".
"""
import math
import os
import re
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "worlds")
P = "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/"

DRONE = """DEF DRONE Mavic2Pro {{
  translation {x} {y} 0.1
  rotation 0 0 1 {yaw}
  controller "<extern>"
  supervisor TRUE
  cameraSlot [
    Camera {{
      width 320
      height 240
      fieldOfView 1.4416
      near 0.05
    }}
  ]
}}
"""
PROPS = """DEF FRUIT Pose {
  translation 0 0 -20
  children [
    Shape {
      appearance PBRAppearance {
        baseColor 0.85 0.05 0.05
        roughness 0.5
        metalness 0
      }
      geometry Sphere {
        radius 0.06
        subdivision 3
      }
    }
  ]
}
DEF SWATTER Pose {
  translation 0 0 -30
  children [
    Shape {
      appearance OldPlywood {
      }
      geometry Box {
        size 0.04 0.35 0.35
      }
    }
  ]
}
"""


def tree(i, x, y, r, crown):
    h = 9.0
    return f"""Solid {{
  translation {x:.2f} {y:.2f} 0
  children [
    Pose {{
      translation 0 0 {h / 2}
      children [
        Shape {{
          appearance RoughOak {{
            colorOverride 0.55 0.42 0.32
            textureTransform TextureTransform {{
              scale {max(1, round(r * 8))} 12
            }}
          }}
          geometry Cylinder {{
            height {h}
            radius {r:.2f}
            subdivision 16
          }}
        }}
      ]
    }}
    Pose {{
      translation 0 0 {3.2 + crown:.2f}
      children [
        Shape {{
          appearance Grass {{
            textureTransform TextureTransform {{
              scale 3 3
            }}
          }}
          geometry Sphere {{
            radius {crown:.2f}
            subdivision 2
          }}
        }}
      ]
    }}
  ]
  name "tree {i}"
  boundingObject Pose {{
    translation 0 0 {h / 2}
    children [
      Cylinder {{
        height {h}
        radius {r:.2f}
      }}
    ]
  }}
  locked TRUE
}}
"""


def bush(i, x, y, r):
    return f"""Solid {{
  translation {x:.2f} {y:.2f} {r * 0.6:.2f}
  children [
    Shape {{
      appearance Grass {{
        textureTransform TextureTransform {{
          scale 2 2
        }}
      }}
      geometry DEF BUSH{i} Sphere {{
        radius {r:.2f}
        subdivision 2
      }}
    }}
  ]
  name "bush {i}"
  boundingObject USE BUSH{i}
  locked TRUE
}}
"""


def forest(seed=7):
    rng = np.random.default_rng(seed)
    items, pts = [], []
    def free(x, y, gap):
        return math.hypot(x, y) > 3.5 and all(math.hypot(x - a, y - b) > gap + ra + 0.0 for a, b, ra in pts)
    n = 0
    while n < 70:
        x, y = rng.uniform(-22, 22, 2)
        r = rng.uniform(0.12, 0.40)
        if free(x, y, 2.6 + r):
            pts.append((x, y, r)); items.append(tree(n, x, y, r, rng.uniform(1.4, 2.4))); n += 1
    k = 0
    while k < 6:                                   # thin saplings (hard to see)
        x, y = rng.uniform(-18, 18, 2)
        if free(x, y, 2.0):
            pts.append((x, y, 0.07)); items.append(tree(n + k, x, y, 0.07, 0.8)); k += 1
    b = 0
    while b < 15:                                  # bushes (low obstacles)
        x, y = rng.uniform(-20, 20, 2)
        r = rng.uniform(0.4, 0.75)
        if free(x, y, 1.5 + r):
            pts.append((x, y, r)); items.append(bush(b, x, y, r)); b += 1
    head = "#VRML_SIM R2025a utf8\n\n" + "".join(f'EXTERNPROTO "{P}{p}.proto"\n' for p in (
        "objects/backgrounds/protos/TexturedBackground", "objects/backgrounds/protos/TexturedBackgroundLight",
        "objects/floors/protos/Floor", "appearances/protos/Grass", "appearances/protos/RoughOak",
        "appearances/protos/OldPlywood", "robots/dji/mavic/protos/Mavic2Pro"))
    world = head + """
WorldInfo {
  info [
    "flyfly: a fruit fly connectome flies the drone. Run: uv run flyfly sim"
  ]
  title "flyfly forest"
  basicTimeStep 8
  defaultDamping Damping {
    linear 0.5
    angular 0.5
  }
}
Viewpoint {
  orientation -0.2 0.05 0.98 2.9
  position 4 -1 2.5
  near 0.1
  follow "Mavic 2 PRO"
  followSmoothness 0.2
}
TexturedBackground {
  texture "noon_cloudy_countryside"
}
TexturedBackgroundLight {
  texture "noon_cloudy_countryside"
}
Floor {
  size 120 120
  tileSize 3 3
  appearance Grass {
  }
}
""" + "".join(items) + PROPS + DRONE.format(x=0, y=0, yaw=0)
    open(os.path.join(OUT, "forest.wbt"), "w").write(world)
    np.savetxt(os.path.join(OUT, "forest_obstacles.csv"), np.array(pts), fmt="%.3f", delimiter=",", header="x,y,radius")
    print("forest.wbt:", len(items), "obstacles")


def drop_node(text, name):
    """Remove every top-level `name { ... }` block."""
    out, i = [], 0
    pat = re.compile(rf"^{re.escape(name)} \{{", re.M)
    while True:
        m = pat.search(text, i)
        if not m:
            out.append(text[i:]); break
        out.append(text[i:m.start()])
        depth, j = 0, m.end() - 1
        while True:
            if text[j] == "{": depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0: break
            j += 1
        i = j + 2
    return "".join(out)


def house(webots_home):
    src = os.path.join(webots_home, "projects/samples/environments/indoor/worlds/apartment.wbt")
    t = open(src).read()
    for name in ("Create", "CreateWall", "E-puck"):
        t = drop_node(t, name)
    t = "".join(l for l in t.splitlines(True) if not re.search(r"(Create|CreateWall|E-puck|E-puckGroundSensors)\.proto", l))
    t = t.replace("basicTimeStep 16", "basicTimeStep 8\n  defaultDamping Damping {\n    linear 0.5\n    angular 0.5\n  }")
    t = re.sub(r'title "[^"]*"', 'title "flyfly house"', t)
    t = re.sub(r"Viewpoint \{.*?\n\}", "Viewpoint {\n  orientation -0.25 0.1 0.96 2.4\n  position -2.5 -6.0 2.2\n"
               "  near 0.05\n  follow \"Mavic 2 PRO\"\n  followSmoothness 0.2\n}", t, count=1, flags=re.S)
    extra = "".join(f'EXTERNPROTO "{P}{p}.proto"\n' for p in ("appearances/protos/OldPlywood", "robots/dji/mavic/protos/Mavic2Pro"))
    t = t.replace("\nWorldInfo", extra + "\nWorldInfo", 1)
    t = t.rstrip() + "\n" + PROPS + DRONE.format(x=-4.65, y=-4.2, yaw=3.14159)
    open(os.path.join(OUT, "house.wbt"), "w").write(t)
    print("house.wbt written from", src)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    forest()
    wh = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("WEBOTS_HOME", "/usr/local/webots")
    house(wh)
