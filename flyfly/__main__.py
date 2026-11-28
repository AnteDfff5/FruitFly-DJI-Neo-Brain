"""flyfly: a fruit fly connectome flies a drone.

  uv run flyfly app                   the app: everything below with buttons (no terminal needed)
  uv run flyfly sim                   Webots (start Webots with webots/worlds/forest.wbt or house.wbt first)
  uv run flyfly sim --test 10         10-minute automatic test with swats and fruit, prints a report
  uv run flyfly drone                 the real drone (laptop on the drone's Wi-Fi)
  uv run flyfly neo --setup           DJI Neo via the DJI Fly app on an Android phone (USB): one-time setup
  uv run flyfly neo --test-sticks     check the joysticks move (Neo on the ground, motors off)
  uv run flyfly neo --camera-angle    measure the Neo camera's angle of view (turn it on the spot)
  uv run flyfly neo                   fly: launch the Neo yourself, then press T in the flyfly window
  uv run flyfly webcam                laptop camera as the fly's eye, nothing flies
  uv run flyfly check                 quick check that the brain responds as it should
"""
import argparse
import json
import os
import random
import sys

from . import config
from .brain import LESIONS


def apply_block(cfg, name):
    """Copy every value of a settings block ([indoor], [neo_keep]) over the setting of the same name."""
    for k, v in cfg.get(name, {}).items():
        secs = [s for s in ("flight", "loom", "cord", "home", "fruit") if k in cfg[s]]
        if len(secs) != 1:
            raise KeyError(f"[{name}] {k}: not exactly one setting with this name")
        cfg[secs[0]][k] = v
    return cfg


def apply_indoor(cfg):
    return apply_block(cfg, "indoor")


def make_sim(cfg, indoor=False):
    """Connect to Webots (the world must be open). Returns (body, world file name)."""
    from .sim import SimBody
    body = SimBody(cfg["brain"]["tick_ms"])
    world = os.path.basename(body.sv.getWorldPath()) if hasattr(body.sv, "getWorldPath") else ""
    if indoor or "house" in world:
        apply_indoor(cfg)
    return body, world


def make_neo(cfg, serial=None, indoor=False):
    """The DJI Neo through the phone, with its settings ([neo_keep], take-off countdown)."""
    from .neo import NeoBody
    apply_block(cfg, "neo_keep")
    if indoor:
        apply_indoor(cfg)
    body = NeoBody(cfg, serial=serial)
    cfg["rest"]["auto_takeoff"] = False         # after the fly's own landing it waits for T
    if body.layout.get("takeoff"):              # take-off button in the setup: it starts by itself, once
        print(f"The Neo takes off by itself in {cfg['flight']['takeoff_countdown']:.0f} s with DJI Fly's take-off "
              "button (SPACE cancels; it must be ON THE GROUND).\n"
              "Launched it by hand instead? Press G before that: flyfly just takes the sticks.")
    else:
        cfg["flight"]["takeoff_countdown"] = 0  # no take-off button in the setup: you launch it, then press G
        print("Launch the Neo yourself, let it hover, then press G (run the setup to let flyfly take off by itself).")
    print("SPACE = land, ESC = let go of the sticks (the Neo hovers, fly it with the phone). "
          "N = self-landing on/off, B = fruit search on/off.")
    return body


def main(argv=None):
    p = argparse.ArgumentParser(prog="flyfly", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["app", "sim", "drone", "neo", "webcam", "check"])
    p.add_argument("--settings", help="settings file (default: settings.toml)")
    p.add_argument("--control", choices=["brain", "shuffled", "reflex"], default="brain",
                   help="brain = fly brain; shuffled = same neurons, random wiring; reflex = no brain (tests)")
    p.add_argument("--indoor", action="store_true", help="lower height and speed limits (automatic in the house sim)")
    p.add_argument("--record", action="store_true", help="record from the start (or press R any time)")
    p.add_argument("--no-sound", action="store_true")
    p.add_argument("--no-self-landing", action="store_true", help="the fly does not land by itself (N key toggles)")
    p.add_argument("--headless", action="store_true", help="no window (automatic tests)")
    p.add_argument("--test", type=float, metavar="MINUTES", help="sim: automatic test of this length, then report")
    p.add_argument("--seed", type=int, help="repeat a flight exactly (default: a new random flight each run; tests: 0)")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--webots", help="Webots install folder (if it is not found automatically)")
    p.add_argument("--setup", action="store_true", help="neo: mark the joysticks and camera picture")
    p.add_argument("--test-sticks", action="store_true", help="neo: move the joysticks a little (motors off)")
    p.add_argument("--camera-angle", action="store_true",
                   help="neo: measure the camera's angle of view (turn the Neo on the spot), for hfov_deg in settings.toml")
    p.add_argument("--phone", help="neo: adb serial of the phone, if several are connected")
    p.add_argument("--lesion", default="none", choices=list(LESIONS),
                   help="silence some neurons (see brain.py LESIONS); real drones: giant_fibre and landing only")
    p.add_argument("--wiring-seed", type=int, help="--control shuffled: which random wiring (default: the seed)")
    a = p.parse_args(argv)
    if a.mode == "app":
        from .gui import main as app_main
        return app_main()
    if a.seed is None:          # neuron noise and exploring directions: different every flight, same in tests
        a.seed = 0 if a.test else random.randrange(100000)
    if a.mode != "check":
        print(f"seed {a.seed} (fly this exact flight again with --seed {a.seed})")
    cfg = config.load(a.settings)
    if a.no_sound or a.headless:
        cfg["sound"]["enabled"] = False
    if a.no_self_landing:
        cfg["landing"]["enabled"] = False

    if not LESIONS[a.lesion][2] and a.mode in ("drone", "neo"):
        raise SystemExit(f"--lesion {a.lesion} is for the simulator only (a real drone could crash)")

    if a.mode == "check":
        from .checks import brain_check
        ok = brain_check(cfg)
        sys.exit(0 if ok else 1)

    from .app import run, SimTest
    if a.mode == "sim":
        if a.webots:
            os.environ["WEBOTS_HOME"] = a.webots
        body, world = make_sim(cfg, a.indoor)
        test = SimTest(body, a.test, a.seed) if a.test else None
        if test:
            cfg["flight"]["takeoff_countdown"] = 1
        stats = run(body, cfg, a.control, show=not a.headless, record=a.record, test=test, seed=a.seed,
                    lesion=a.lesion, wiring_seed=a.wiring_seed)
        if test:
            r = test.report(stats, a.control)
            r["world"] = world
            r["self_landing"] = cfg["landing"]["enabled"]
            r["lesion"] = a.lesion
            r["wiring_seed"] = a.wiring_seed
            print(json.dumps(r, indent=1))
            os.makedirs("results", exist_ok=True)
            tag = "" if cfg["landing"]["enabled"] else "_nolanding"
            tag += "" if a.lesion == "none" else f"_lesion-{a.lesion}"
            tag += "" if a.wiring_seed is None else f"_wiring{a.wiring_seed}"
            with open(os.path.join("results", f"simtest_{world.replace('.wbt', '')}_{a.control}{tag}_seed{a.seed}.json"), "w") as f:
                json.dump(r, f, indent=1)
    elif a.mode == "drone":
        from .drone import DroneBody
        if a.indoor:
            apply_indoor(cfg)
        run(DroneBody(cfg), cfg, a.control, show=True, record=a.record, seed=a.seed, lesion=a.lesion)
    elif a.mode == "neo":
        if a.setup:
            from .neo_setup import setup
            setup(a.phone)
            return
        if a.test_sticks:
            from .neo_setup import test_sticks
            test_sticks(cfg, a.phone)
            return
        if a.camera_angle:
            from .camera_angle import main as camera_angle
            camera_angle(cfg, a.phone)
            return
        body = make_neo(cfg, a.phone, a.indoor)
        run(body, cfg, a.control, show=True, record=a.record, seed=a.seed, lesion=a.lesion)
    elif a.mode == "webcam":
        from .webcam import WebcamBody
        run(WebcamBody(a.camera), cfg, a.control, show=not a.headless, record=a.record, seed=a.seed, flying_start=True,
            lesion=a.lesion)


if __name__ == "__main__":
    main()
