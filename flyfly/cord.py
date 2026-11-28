"""The nerve cord: eyes -> brain inputs, brain outputs -> drone commands.

What the brain decides (spiking MCNS neurons):
  turn toward fruit         fruit (LC10) -> ... -> DNa02 on that side
  turn toward goal / wander PFL3 (goal steering) -> DNa02, crossed
  which side an obstacle is LPLC1 -> DNp06 on that side
  escape or not             LC4 + LPLC2 -> giant fiber (DNp01) -> TTMn jump motor neuron
  which side a threat is    DNp04 on the threat side
  land or not               LPLC4 -> DNp07 landing neuron
  take off again            (while landed) looming -> TTMn

What this file decides (hand-written, like the fly's motor circuits we do not simulate):
  how strongly each neuron moves the drone, priorities, height keeping, speed,
  remembering home (path integration), buttons and safety.
"""
import math
import re

import numpy as np

STATES = ("GROUNDED", "TAKEOFF", "FLY", "ESCAPE", "LANDING")


def ramp(x, a, b):
    return float(np.clip((x - a) / (b - a), 0.0, 1.0))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class OU:
    """Slowly varying random signal (Ornstein-Uhlenbeck), mean 0, sd 1."""

    def __init__(self, tau, rng):
        self.tau, self.rng, self.z = tau, rng, 0.0

    def step(self, dt):
        a = dt / self.tau
        self.z += -a * self.z + math.sqrt(2 * a) * self.rng.standard_normal()
        return self.z


def compass_neurons(brain):
    """The fly's compass (EPG: which way it is heading) and goal neurons (FC2: which way it wants to go), with
    the direction each one stands for (degrees, counted like the drone's yaw: + = to the left). Read from the
    MCNS names: EPG(PB08)_L<k> -> 45 (8 - k), EPG(PB08)_R<k> -> 45 (k - 1) (8 bridge glomeruli a side, 45 degrees
    apart); FC2A/B/C_C<j>_<side> -> 40 (9 - j) - 10 (9 fan-shaped body columns around the circle). The 10 degrees
    were fitted: with them the compass settles closest to the goal (10 degrees off on average over 16 goal
    directions, at most 22; with 45-degree columns 16 and 37).
    Returns (epg indices, epg degrees, fc2 indices, fc2 degrees), or None if the brain file has no names."""
    names = getattr(brain, "instances", None)
    if not names:
        return None
    epg, fc2 = [], []
    for i, name in enumerate(names):
        m = re.match(r"EPG\(PB08\)_([LR])(\d)$", name)
        if m:
            k = int(m.group(2))
            epg.append((i, 45.0 * (8 - k) if m.group(1) == "L" else 45.0 * (k - 1)))
        m = re.match(r"FC2[ABC]_C(\d+)_[LR]$", name)
        if m:
            fc2.append((i, 40.0 * (9 - int(m.group(1))) - 10.0))
    if len(epg) < 32 or len(fc2) < 60:
        return None
    return (np.array([i for i, _ in epg]), np.radians([d for _, d in epg]),
            np.array([i for i, _ in fc2]), np.radians([d for _, d in fc2]))


def bump(directions, centre, peak):
    """Activity bump on a ring of neurons: peak Hz at `centre` (rad), falling off as a cosine, 0 behind."""
    return peak * np.maximum(0.0, np.cos(directions - centre))


class HomeByDistance:
    """Where home is, in the drone's own frame (m ahead, m to the left), without knowing the heading: turned by
    the turn rate the eyes measure, moved by the commanded speed, and pulled to the distance DJI Fly shows
    (a small Kalman filter). Tested on recorded pretend-phone flights: mean error 4-6 m, against 19 m when
    only commands are added up."""

    def __init__(self):
        self.p = np.zeros(2)
        self.P = np.eye(2) * 0.05

    def step(self, dt, turn_left, fwd, right):
        a = turn_left * dt
        F = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])   # an exact turn
        self.p = F @ self.p + np.array([-fwd, right]) * dt
        qv = (0.25 + 0.5 * math.hypot(fwd, right)) ** 2 * dt * dt * 4              # the speed is poorly known
        qw = (math.radians(4) + 0.15 * abs(turn_left)) ** 2 * dt * dt * 4
        G = np.array([self.p[1], -self.p[0]])
        self.P = F @ self.P @ F.T + np.eye(2) * qv + np.outer(G, G) * qw

    def distance(self, d, sd=0.8):
        r = math.hypot(*self.p)
        if r < 0.3:
            if d > 1.0:      # believed home is here, but DJI Fly says d m: keep the direction, which is now unknown
                u = self.p / r if r > 1e-3 else np.array([1.0, 0.0])
                self.p, self.P = u * d, np.eye(2) * d * d
            return
        H = (self.p / r)[None, :]
        K = (self.P @ H.T) / float((H @ self.P @ H.T)[0, 0] + sd * sd)
        self.p = self.p + (K * (d - r)).ravel()
        self.P = (np.eye(2) - K @ H) @ self.P


class Command:
    def __init__(self, fwd=0.0, right=0.0, up=0.0, yaw_rate=0.0, action=None):
        self.fwd, self.right, self.up, self.yaw_rate, self.action = fwd, right, up, yaw_rate, action

    def as_tuple(self):
        return (self.fwd, self.right, self.up, self.yaw_rate)


class Cord:
    def __init__(self, cfg, brain=None, seed=0, mode="brain"):
        """mode 'brain' = the fly brain decides; 'reflex' = no brain (control experiment):
        the same eyes drive the drone directly with simple rules."""
        self.cfg, self.brain, self.mode = cfg, brain, mode
        self.rng = np.random.default_rng(seed)
        ex, la, re = cfg["explore"], cfg["landing"], cfg["rest"]
        self.n_explore = (OU(ex["tau_s"], self.rng), OU(ex["tau_s"], self.rng))
        self.n_land = OU(la["tau_s"], self.rng)
        self.n_rest = OU(re["tau_s"], self.rng)
        self.n_height = OU(cfg["flight"]["height_wander_s"], self.rng)
        self.self_landing = bool(la["enabled"])
        self.speed_scale = 1.0           # speed slider in the window: 0 = hover in place (still turns), 2 = double
        self.state, self.why = "GROUNDED", "start"
        self.t = 0.0
        self.countdown = float(cfg["flight"]["takeoff_countdown"])
        self.x = self.y = 0.0                # position relative to home (m), world frame
        self.home_mode = False
        self.home_arrived = False
        self.leashed = False
        self.escape_until = self.alert_until = -1.0
        self.escape_cmd = Command()
        self.land_since = None
        self.flight_start = self.rest_start = 0.0
        self.center_side = 0                 # tie-break for obstacles straight ahead: -1 left, +1 right
        self.fruit_was_on = False
        self.events = []
        self.rates = {}
        self.inputs = {}
        self.h_target = cfg["flight"]["start_height"]
        self.trim = (brain.trim.get("DNa02", np.ones(2)) if brain is not None else np.ones(2))
        self.trim_compass = (brain.trim.get("compass", self.trim) if brain is not None else self.trim)
        self.pending = None
        self.last_cmd = Command()
        self.turn_f = self.avoid_f = self.near_f = 0.0
        self.fx_prev, self.fvx = None, 0.0
        self.goal_heading = None
        self.next_goal_change = 0.0
        self.blocked_for = 0.0
        # steering toward a goal: the fly's own compass circuit (heading on EPG, goal on FC2, the brain works out
        # which way to turn), or the older way (flyfly works out "goal is left/right" and drives PFL3 with it)
        ex = cfg["explore"]
        self.compass = compass_neurons(brain) if (brain is not None and mode == "brain" and ex.get("compass")) else None
        self.n_compass = OU(ex["tau_s"], self.rng)
        self.wall = [False, False, False]    # a plain wall (no texture) left / ahead / right, treated as close
        self.hbd = None                      # home from DJI Fly's distance read-out (DJI Neo outdoors)
        self.neo = False                     # the drone tells its distance from home (DJI Neo): see key("h")
        self.home_dist_seen = None
        self.hbd_off = False
        self.hbd_last = None

    # ------------------------------------------------------------------ buttons
    def key(self, k):
        """k: 't' take off, 'g' take over (already flying, launched by hand), 'space' land, 'esc' emergency stop,
        'h' go home / resume, 'n' self-landing on/off."""
        if k in ("t", "g") and self.state == "GROUNDED":
            self._takeoff("user", "takeover" if k == "g" else "takeoff")
        elif k == "space":
            if self.state == "GROUNDED":
                self.countdown = 0.0                         # cancel automatic takeoff
            else:
                self._land("user")
        elif k == "esc":
            self.state, self.why = "GROUNDED", "stopped"
            self.countdown = 0.0
            self.pending = None                              # nothing queued (e.g. a take-off) survives a stop
            self.events.append("stop")
            return Command(action="stop")
        elif k == "h":
            self.home_mode = not self.home_mode
            self.home_arrived = False
            self.events.append("home" if self.home_mode else "explore")
            if self.home_mode and self.neo and (self.home_dist_seen is None or self.hbd is None):
                self.events.append("home_guess")                 # DJI Neo without DJI Fly's distance: rough
        elif k == "n":
            self.self_landing = not self.self_landing
            self.events.append("self_landing_on" if self.self_landing else "self_landing_off")
        return None

    def _takeoff(self, why, action="takeoff"):
        self.state, self.why = "TAKEOFF", why
        self.pending = Command(action=action)
        self.events.append("takeoff")

    def _land(self, why):
        if self.state in ("FLY", "ESCAPE", "TAKEOFF"):
            self.state, self.why = "LANDING", why
            self.pending = Command(action="land")
            self.events.append("land_" + why)

    # ------------------------------------------------------------------ main step
    def tick(self, sense, eyes, dt):
        """sense: dict from the drone (see drone.py). eyes: dict from Eyes. Returns (Command, info)."""
        c, fl = self.cfg, self.cfg["flight"]
        self.t += dt
        fruit = eyes["fruit"] if eyes is not None else None
        psi = sense.get("yaw", 0.0)
        h = sense.get("height")
        battery = sense.get("battery")
        flying = sense.get("flying", False)
        if "home_dist" in sense:
            self.neo, self.home_dist_seen = True, sense["home_dist"]

        # ---------------- state bookkeeping
        if self.state == "GROUNDED" and self.why == "start" and self.countdown > 0:
            self.countdown -= dt
            if self.countdown <= 0:
                self._takeoff("start")
        if self.state == "TAKEOFF" and flying and (h is None or h >= fl["start_height"] - 0.15):
            self.state, self.flight_start = "FLY", self.t
            if self.why == "start":                                  # home = where it was turned on
                self.x, self.y = 0.0, 0.0
        if self.state == "TAKEOFF" and sense.get("takeoff_failed"):     # DJI Neo: still on the ground
            self.state, self.why = "GROUNDED", "takeoff_failed"
            self.events.append("takeoff_failed")
        if self.state in ("TAKEOFF", "FLY", "ESCAPE") and sense.get("landed_itself"):   # DJI Fly landed it, or you did
            self.state, self.why = "GROUNDED", "landed"
            self.rest_start = self.t
            self.events.append("landed_itself")
        if self.state == "LANDING" and not flying:
            self.state = "GROUNDED"
            self.rest_start = self.t
        if self.state == "ESCAPE" and self.t >= self.escape_until:
            self.state = "FLY"
        if self.state in ("FLY", "ESCAPE") and not flying and self.t - self.flight_start > 3:
            self.state, self.why = "GROUNDED", "crash"            # touched down without being asked
            self.events.append("crash")

        # ---------------- safety
        age = sense.get("frame_age", 0.0)
        if self.state in ("FLY", "ESCAPE") and age > c["safety"]["video_land_s"]:
            self._land("safety")
        if battery is not None and battery < c["safety"]["battery_land"] and self.state in ("FLY", "ESCAPE"):
            self._land("safety")

        # ---------------- home vector (path integration)
        yours = bool(sense.get("user_has_sticks"))               # you fly it: the fly's commands do not count
        if flying:
            v = sense.get("vel_world")
            if v is not None:
                self.x += v[0] * dt
                self.y += v[1] * dt
            elif not yours:
                f, r = self.last_cmd.fwd, self.last_cmd.right
                self.x += (f * math.cos(psi) + r * math.sin(psi)) * dt
                self.y += (f * math.sin(psi) - r * math.cos(psi)) * dt
        self._home_by_distance(sense, eyes, dt, psi, flying, yours)
        dist = math.hypot(self.x, self.y)
        home_err = wrap(math.atan2(-self.y, -self.x) - psi)     # + = home is to the left
        lc = c["home"]["leash"]
        self.leashed = dist > lc or (self.leashed and dist > lc - 3)

        # ---------------- what the brain gets
        inp = {k: 0.0 for k in ("fruit_L", "fruit_R", "LPLC1_L", "LPLC1_R", "loom_L", "loom_R",
                                "PFL3_L", "PFL3_R", "landing_L", "landing_R")}
        alert = self.t < self.alert_until
        airborne = self.state in ("FLY", "ESCAPE")
        lo = c["loom"]
        if eyes is not None:
            eL, eC, eR = eyes["exp_L"], eyes["exp_C"], eyes["exp_R"]
            moving = self.last_cmd.fwd > 0.2
            # a plain wall gives no motion signal: treat it as close. It is noticed while flying forward; with
            # blank_memory it stays "close" for as long as it fills that part of the view, also while backing off
            # (otherwise the obstacle neurons fall silent at once and nothing turns the fly away from it)
            blank = (bool(eyes.get("blank_L")), bool(eyes["blank"]), bool(eyes.get("blank_R")))
            keep = lo.get("blank_memory", False)
            self.wall = [airborne and b and ((moving) or (keep and w)) for b, w in zip(blank, self.wall)]
            if self.wall[1]:
                eC = max(eC, lo["blank_drive"])
            if self.wall[0]:
                eL = max(eL, lo["blank_drive"])
            if self.wall[2]:
                eR = max(eR, lo["blank_drive"])
            # obstacle straight ahead: pick a side (the less cluttered one) and stick to it
            if ramp(eC, lo["obstacle_start"], lo["obstacle_full"]) > 0.2:
                if self.center_side == 0:
                    self.center_side = -1 if eL > eR else 1 if eR > eL else int(self.rng.choice([-1, 1]))
            else:
                self.center_side = 0
            # the centre counts more for the eye on the side we will NOT turn to (so we turn away from it)
            wl, wr = (0.6, 0.4) if self.center_side >= 0 else (0.4, 0.6)
            oL = max(ramp(eL, lo["obstacle_start"], lo["obstacle_full"]), wl * ramp(eC, lo["obstacle_start"], lo["obstacle_full"]))
            oR = max(ramp(eR, lo["obstacle_start"], lo["obstacle_full"]), wr * ramp(eC, lo["obstacle_start"], lo["obstacle_full"]))
            if airborne:
                inp["LPLC1_L"], inp["LPLC1_R"] = lo["obstacle_hz"] * oL, lo["obstacle_hz"] * oR
            # fast looming (a swat, something thrown): LC4 + LPLC2, on the ground too (escape take-off)
            sL, sC, sR = (eyes.get("esc_L", eL), eyes.get("esc_C", eC), eyes.get("esc_R", eR))
            inp["loom_L"] = lo["escape_hz"] * ramp(max(sL, sC), lo["escape_start"], lo["escape_full"])
            inp["loom_R"] = lo["escape_hz"] * ramp(max(sR, sC), lo["escape_start"], lo["escape_full"])
        follow = fruit is not None and airborne and not alert and not self.home_mode
        if follow:
            fc = c["fruit"]
            fx = fruit["x"]
            # how fast the fruit slides across the view: aim a little ahead of where it is
            # (corrects for the delay between seeing it and the turn happening; flies use target motion too)
            vx = (fx - self.fx_prev) / dt if self.fx_prev is not None else 0.0
            self.fvx += min(1.0, dt / 0.15) * (vx - self.fvx)
            self.fx_prev = fx
            xp = fx + fc.get("lead_s", 0.0) * self.fvx
            w = fc.get("steer_width", 0.6)
            inp["fruit_L"] = fc["drive_hz"] * float(np.clip(0.5 - xp / w, 0, 1))
            inp["fruit_R"] = fc["drive_hz"] * float(np.clip(0.5 + xp / w, 0, 1))
        else:
            self.fx_prev, self.fvx = None, 0.0
        if fruit is not None and not self.fruit_was_on:
            self.events.append("fruit")
        self.fruit_was_on = fruit is not None
        going_home = (self.home_mode or self.leashed) and airborne
        ex = c["explore"]
        goal_dir, goal_hz = None, 0.0                    # for the compass: where to go (world, rad) and how strongly
        if going_home and not self.home_arrived:
            hc = c["home"]
            lead = c["explore"].get("lead_s", 0.0) * self._turn_rate(sense)
            inp["PFL3_L"], inp["PFL3_R"] = self._goal_drive(home_err + lead, hc["base_hz"], hc["goal_hz"])
            goal_dir, goal_hz = psi + home_err + lead, ex.get("compass_fc2_hz", 150.0) * hc["goal_hz"] / ex["goal_hz"]
        elif airborne and not follow:
            # explore like a fly: hold a goal direction (menotaxis), pick a new one every so often.
            # The goal steering neurons (PFL3) get "goal is left/right of my heading" and steer.
            if self.goal_heading is None or self.t >= self.next_goal_change:
                self._new_goal(psi, dist)
            # stuck behind obstacles for a while: choose a new direction
            if abs(self.avoid_f) > ex["blocked_hz"]:
                self.blocked_for += dt
                if self.blocked_for > ex["blocked_s"]:
                    self._new_goal(psi, dist, away=True)
            else:
                self.blocked_for = 0.0
            err = wrap(self.goal_heading - psi)
            # aim ahead: while already turning toward the goal, ease off early (no swinging past it)
            err += ex.get("lead_s", 0.0) * self._turn_rate(sense)
            gl, gr = self._goal_drive(err, ex["base_hz"], ex["goal_hz"])
            inp["PFL3_L"] = max(0.0, gl + ex["noise_hz"] * self.n_explore[0].step(dt))
            inp["PFL3_R"] = max(0.0, gr + ex["noise_hz"] * self.n_explore[1].step(dt))
            if self.compass is not None:                # compass: the goal wobbles a little instead (neurons are
                wob = math.radians(ex.get("compass_noise_deg", 10.0)) * self.n_compass.step(dt)   # never quite steady)
                goal_dir, goal_hz = psi + err + wob, ex.get("compass_fc2_hz", 150.0)
        la = c["landing"]
        may_land = (self.state == "FLY" and self.self_landing and not follow and not alert and not going_home
                    and self.t - self.flight_start > la["min_flight_s"])
        if may_land:
            z = max(0.0, la["sd_hz"] * self.n_land.step(dt))
            inp["landing_L"] = inp["landing_R"] = z
        re = c["rest"]
        resting = self.state == "GROUNDED" and self.why == "fly" and re["auto_takeoff"]
        if resting and self.t - self.rest_start > re["min_rest_s"]:
            z = max(0.0, re["sd_hz"] * self.n_rest.step(dt))
            inp["loom_L"] += z
            inp["loom_R"] += z
        self.inputs = inp

        compass_on = self.compass is not None and airborne
        if compass_on:                                   # the brain works out the turn itself: no PFL3 drive from us
            inp["PFL3_L"] = inp["PFL3_R"] = 0.0

        # ---------------- run the brain (or the no-brain control)
        if self.mode == "brain":
            for k, v in inp.items():
                self.brain.set_input(k, v)
            if self.compass is not None:
                ei, ed, fi, fd = self.compass
                self.brain.set_each("EPG", ei, bump(ed, psi, ex.get("compass_epg_hz", 150.0)) if compass_on else None)
                self.brain.set_each("FC2", fi, bump(fd, goal_dir, goal_hz) if (compass_on and goal_dir is not None) else None)
            r = self.brain.run(dt * 1000.0)              # as long as the step really took (real drones: measured)
        else:
            r = self._reflex(inp)
        self.rates = r

        # ---------------- brain -> decisions
        cc = c["cord"]
        ttmn = r["TTMn_L"] + r["TTMn_R"]
        threat_left = r["DNp04_L"] - r["DNp04_R"]                     # > 0: threat on the left
        gf = (r["GF_L"] + r["GF_R"]) / 2
        # escape = giant fiber strongly active AND the jump motor neuron fires (single stray TTMn spikes are ignored)
        if self.state == "FLY" and ttmn >= cc["escape_ttmn_hz"] and gf >= cc["escape_gf_hz"]:
            side = 1.0 if threat_left > 0 else -1.0 if threat_left < 0 else float(self.rng.choice([-1, 1]))
            up = cc["escape_up"] if (h is None or h < fl["max_height"] - 0.3) else -cc["escape_up"]
            self.escape_cmd = Command(fwd=-cc["escape_back"], right=side * cc["escape_side"], up=up, yaw_rate=0.0)
            self.state, self.escape_until = "ESCAPE", self.t + cc["escape_time"]
            self.alert_until = self.t + cc["escape_time"] + cc["alert_time"]
            self.events.append("escape")
        if self.state == "FLY" and self.self_landing:      # N switches the fly's own landing off completely
            dnp07 = (r["DNp07_L"] + r["DNp07_R"]) / 2
            if dnp07 >= cc["land_dnp07_hz"]:
                self.land_since = self.t if self.land_since is None else self.land_since
                if self.t - self.land_since >= cc["land_hold_s"]:
                    self._land("fly")
            else:
                self.land_since = None
        if (resting and self.t - self.rest_start > re["min_rest_s"] and ttmn >= cc["takeoff_ttmn_hz"]
                and (battery is None or battery >= c["safety"]["battery_no_takeoff"])):
            self._takeoff("fly")

        # ---------------- commands
        cmd = Command()
        if self.state == "ESCAPE":
            cmd = Command(*self.escape_cmd.as_tuple())
        elif self.state == "TAKEOFF":
            cmd.up = fl["max_up"] if (flying and h is not None and h < fl["start_height"]) else 0.0
        elif self.state == "FLY":
            gain = cc.get("fruit_turn_per_hz", cc["turn_per_hz"]) if follow else cc["turn_per_hz"]
            trim = self.trim
            if compass_on and not follow:                # the compass makes DNa02 fire less: a stronger gain
                gain *= ex.get("compass_turn_gain", 1.0)
                trim = self.trim_compass
            turn = gain * (trim[1] * r["DNa02_R"] - trim[0] * r["DNa02_L"])
            # obstacle side: DNp06 (from LPLC1) + DNp04 (from LC4/LPLC2, which also excite the opposite DNp06)
            avoid = (r["DNp06_L"] - r["DNp06_R"]) + 0.5 * (r["DNp04_L"] - r["DNp04_R"])   # > 0: on the left
            turn += cc["avoid_turn_per_hz"] * avoid
            # each side's command is one neuron counted over 50 ms, so it is jumpy: smooth it like a body would
            # exploring/fruit turns are smoothed a lot (no wobble); obstacle turns react faster
            a_s = min(1.0, dt / (cc.get("follow_smooth_s", cc["smooth_s"]) if follow else cc["smooth_s"]))
            a_o = min(1.0, dt / cc["avoid_smooth_s"])
            self.turn_f += a_s * (turn - cc["avoid_turn_per_hz"] * avoid - self.turn_f)
            self.avoid_f += a_o * (avoid - self.avoid_f)
            cmd.yaw_rate = float(np.clip(self.turn_f + cc["avoid_turn_per_hz"] * self.avoid_f, -cc["max_turn"], cc["max_turn"]))
            cmd.right = float(np.clip(cc["avoid_side_per_hz"] * self.avoid_f, -0.6, 0.6))
            speed = fl["alert_cruise"] if alert else fl["cruise"]
            if follow:
                speed = float(np.clip(fl["fruit_speed_gain"] * (c["fruit"]["hold_size"] - 2 * fruit["r"]), -0.3, fl["max_speed"]))
            if going_home:
                if dist < c["home"]["arrive_radius"] and self.home_mode:
                    if not self.home_arrived:
                        self.events.append("home_arrived")
                    self.home_arrived = True
                speed = 0.0 if self.home_arrived else fl["cruise"] * max(0.2, math.cos(home_err))
            speed *= self.speed_scale                   # the speed slider (braking and escapes are not scaled)
            # brake when the obstacle neurons fire (smoothed like the obstacle turn)
            near = r["DNp06_L"] + r["DNp06_R"] + 0.5 * (r["DNp04_L"] + r["DNp04_R"])
            self.near_f += a_o * (near - self.near_f)
            speed -= cc["avoid_slow_per_hz"] * self.near_f
            if eyes is not None and eyes["blank"] and not follow:
                speed = min(speed, -0.05)               # plain wall ahead: back off a little, let the turn happen
            cmd.fwd = float(np.clip(speed, -fl.get("max_reverse", 0.5), fl["max_speed"] * max(1.0, self.speed_scale)))
            # height: slow random wandering between the limits, or follow the fruit up/down
            if h is not None:
                mid = (fl["min_height"] + fl["max_height"]) / 2
                half = (fl["max_height"] - fl["min_height"]) / 2
                self.h_target = mid + half * math.tanh(0.8 * self.n_height.step(dt))
                if going_home:
                    self.h_target = fl["start_height"]
                up = fl["height_gain"] * (self.h_target - h)
                if follow:
                    up = -fl["fruit_height_gain"] * fruit["y"]
                    if (h < fl["min_height"] and up < 0) or (h > fl["max_height"] and up > 0):
                        up = 0.0
                cmd.up = float(np.clip(up, -fl["max_up"], fl["max_up"]))
        no_video = self.state in ("FLY", "ESCAPE") and (age > c["safety"]["video_hover_s"] or bool(sense.get("video_frozen")))
        if no_video:
            cmd = Command()                                             # can't see: hover
        if self.pending is not None:
            cmd.action = self.pending.action
            self.pending = None
        self.last_cmd = cmd
        info = dict(state=self.state, why=self.why, rates=r, inputs=inp, home=(self.x, self.y, dist),
                    home_mode=self.home_mode, home_arrived=self.home_arrived, leashed=self.leashed,
                    alert=alert, follow=follow, self_landing=self.self_landing, events=list(self.events),
                    countdown=self.countdown if (self.state == "GROUNDED" and self.why == "start") else 0.0,
                    h_target=self.h_target, no_video=no_video)
        self.events = []                                                 # each event is reported once
        return cmd, info

    def _home_by_distance(self, sense, eyes, dt, psi, flying, yours):
        """DJI Neo outdoors: DJI Fly shows the distance from home. Use it (see HomeByDistance) and put the
        result into x, y, so everything else (leash, going home, the app's arrow) works unchanged."""
        d = sense.get("home_dist")
        if d is None or not flying or self.hbd_off:
            return
        if self.hbd is None:
            r0 = math.hypot(self.x, self.y)
            if abs(r0 - d) > 2.0 + 0.5 * max(r0, d):              # DJI's home point is somewhere else (taken over
                self.hbd_off = True                               # far from it): its distance is no use
                return
            self.hbd = HomeByDistance()
            if r0 > 1.0:                  # first reading in mid-flight (first flight: the digits were just learned):
                hx, hy = -self.x, -self.y                         # start from flyfly's own guess, at DJI's distance
                c, sn = math.cos(psi), math.sin(psi)
                self.hbd.p = np.array([hx * c + hy * sn, -hx * sn + hy * c]) * (d / r0)
                self.hbd.P = np.eye(2) * max(1.0, 0.5 * d) ** 2
        w = (eyes or {}).get("yaw_rate")
        turn_left = -w if w is not None else -math.radians(self.last_cmd.yaw_rate)
        f, r = (0.0, 0.0) if yours else (self.last_cmd.fwd, self.last_cmd.right)
        self.hbd.step(dt, turn_left, f, r)
        if d != self.hbd_last:
            self.hbd.distance(d)
            self.hbd_last = d
        px, py = self.hbd.p                                       # home: px ahead, py to the left
        r = math.hypot(px, py)
        if r > 1e-6:                                              # how far: what DJI Fly shows; which way: the filter
            px, py = px * d / r, py * d / r
        hx, hy = px * math.cos(psi) - py * math.sin(psi), px * math.sin(psi) + py * math.cos(psi)
        self.x, self.y = -hx, -hy

    # ------------------------------------------------------------------ goal steering helpers
    def _turn_rate(self, sense):
        """How fast we are turning (rad/s, + = right): the gyro, or our own turn command if there is none."""
        w = sense.get("yaw_rate")
        return w if w is not None else math.radians(self.last_cmd.yaw_rate)

    @staticmethod
    def _goal_drive(err, base, gain):
        """Heading error (rad, + = goal to the left) -> PFL3 drive. PFL3 left makes the fly turn right."""
        s = -math.sin(err) if math.cos(err) > 0 else (-1.0 if err > 0 else 1.0)
        return base + gain * max(0.0, s), base + gain * max(0.0, -s)

    def _new_goal(self, psi, dist, away=False):
        ex = self.cfg["explore"]
        turn = math.radians(self.rng.normal(0, ex["turn_sd_deg"]))
        if away:                                          # blocked: turn well away from the current goal
            turn = math.radians(self.rng.choice([-1, 1]) * self.rng.uniform(90, 150))
        g = (self.goal_heading if self.goal_heading is not None else psi) + turn
        leash = self.cfg["home"]["leash"]
        if dist > 0.6 * leash:                            # far out: lean back toward home so it keeps exploring
            home = math.atan2(-self.y, -self.x)
            w = (dist - 0.6 * leash) / (0.4 * leash)
            g = home + wrap(g - home) * max(0.0, 1.0 - w)
        self.goal_heading = wrap(g)
        self.next_goal_change = self.t + self.rng.uniform(ex["change_min_s"], ex["change_max_s"])
        self.blocked_for = 0.0

    # ------------------------------------------------------------------ control experiment
    def _reflex(self, inp):
        """No brain: the same inputs mapped straight to 'neuron-like' outputs with simple rules,
        so the rest of the cord works unchanged. Used to test whether the brain adds anything."""
        r = {k: 0.0 for k in ("DNa02_L", "DNa02_R", "DNp06_L", "DNp06_R", "DNp04_L", "DNp04_R",
                              "TTMn_L", "TTMn_R", "DNp07_L", "DNp07_R", "GF_L", "GF_R")}
        r["DNa02_L"] = inp["fruit_L"] + 0.8 * inp["PFL3_R"]
        r["DNa02_R"] = inp["fruit_R"] + 0.8 * inp["PFL3_L"]
        r["DNp06_L"], r["DNp06_R"] = 3 * inp["LPLC1_L"], 3 * inp["LPLC1_R"]
        r["DNp04_L"], r["DNp04_R"] = 4 * inp["loom_L"], 4 * inp["loom_R"]
        r["TTMn_L"] = r["TTMn_R"] = 40.0 if max(inp["loom_L"], inp["loom_R"]) > 20 else 0.0
        r["GF_L"] = r["GF_R"] = 200.0 if max(inp["loom_L"], inp["loom_R"]) > 20 else 0.0
        r["DNp07_L"] = r["DNp07_R"] = 10 * inp["landing_L"]
        return r
