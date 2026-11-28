"""Nerve-cord logic without a simulator: states, buttons, escape, home steering."""
import math
from flyfly.config import load
from flyfly.brain import Brain
from flyfly.cord import Cord

EYES_CALM = dict(fruit=None, exp_L=0.0, exp_C=0.0, exp_R=0.0, blank=False)


def sense(flying=True, h=1.2, yaw=0.0, t=0.0):
    return dict(t=t, frame=None, frame_age=0.0, height=h, yaw=yaw, yaw_rate=0.0, flying=flying,
                vel_world=None, battery=90.0)


def test_countdown_then_takeoff_and_space_lands():
    cfg = load()
    c = Cord(cfg, Brain(), seed=1)
    acts = []
    for _ in range(int(cfg["flight"]["takeoff_countdown"] / 0.05) + 2):
        cmd, info = c.tick(sense(flying=False, h=0.05), EYES_CALM, 0.05)
        acts.append(cmd.action)
    assert "takeoff" in acts and c.state == "TAKEOFF"
    for _ in range(5):
        c.tick(sense(), EYES_CALM, 0.05)
    assert c.state == "FLY"
    c.key("space")
    cmd, info = c.tick(sense(), EYES_CALM, 0.05)
    assert cmd.action == "land" and c.state == "LANDING"
    c.tick(sense(flying=False, h=0.05), EYES_CALM, 0.05)
    assert c.state == "GROUNDED" and c.why == "user"
    for _ in range(200):                    # user-landed: never takes off by itself
        cmd, _ = c.tick(sense(flying=False, h=0.05), dict(EYES_CALM, exp_C=9.0), 0.05)
        assert cmd.action != "takeoff"


def flying_cord(cfg, mode="brain"):
    c = Cord(cfg, Brain() if mode == "brain" else None, seed=2, mode=mode)
    c.state, c.why, c.countdown, c.flight_start = "FLY", "start", 0.0, 0.0
    return c


def test_fast_looming_from_left_escapes_to_the_right():
    cfg = load()
    c = flying_cord(cfg)
    eyes = dict(EYES_CALM, exp_L=8.0)
    for _ in range(10):
        cmd, info = c.tick(sense(), eyes, 0.05)
        if c.state == "ESCAPE":
            break
    assert c.state == "ESCAPE"
    cmd, info = c.tick(sense(), eyes, 0.05)
    assert cmd.right > 0.5 and cmd.up > 0


def test_obstacle_on_left_turns_right_without_escape():
    cfg = load()
    c = flying_cord(cfg)
    turns = []
    for _ in range(20):
        cmd, info = c.tick(sense(), dict(EYES_CALM, exp_L=2.0), 0.05)
        turns.append(cmd.yaw_rate)
        assert c.state == "FLY"
    assert sum(turns[5:]) / 15 > 10            # deg/s to the right


def test_home_steering_turns_the_right_way():
    cfg = load()
    for home_side, expect in (("right", 1), ("left", -1)):
        c = flying_cord(cfg)
        c.home_mode = True
        # drone 5 m north of home, facing east: home is to its right (south)
        c.x, c.y = 0.0, 5.0 if home_side == "right" else -5.0
        turns = []
        for _ in range(20):
            cmd, _ = c.tick(sense(yaw=0.0), EYES_CALM, 0.05)
            turns.append(cmd.yaw_rate)
        assert expect * sum(turns[4:]) / 16 > 5, (home_side, turns)


def test_escape_key_stops_motors():
    c = flying_cord(load())
    cmd = c.key("esc")
    assert cmd.action == "stop" and c.state == "GROUNDED"


def test_g_takes_over_instead_of_taking_off():
    from flyfly.config import load
    from flyfly.cord import Cord
    c = Cord(load(), None, mode="reflex")
    c.countdown = 0.0
    c.key("g")
    assert c.state == "TAKEOFF" and c.pending.action == "takeover"


def test_starts_by_itself_even_with_self_landing_off():
    cfg = load()
    cfg["landing"]["enabled"] = False
    c = Cord(cfg, Brain(), seed=1)
    acts = [c.tick(sense(flying=False, h=0.05), EYES_CALM, 0.05)[0].action
            for _ in range(int(cfg["flight"]["takeoff_countdown"] / 0.05) + 2)]
    assert "takeoff" in acts and c.state == "TAKEOFF" and not c.self_landing


def test_speed_slider_scales_cruising():
    cfg = load()
    fwd = {}
    for scale in (0.0, 1.0, 2.0):
        c = Cord(cfg, None, seed=1, mode="reflex")
        c.state, c.why, c.countdown, c.flight_start = "FLY", "start", 0.0, 0.0
        c.speed_scale = scale
        for _ in range(5):
            cmd, _ = c.tick(sense(), EYES_CALM, 0.05)
        fwd[scale] = cmd.fwd
    assert abs(fwd[0.0]) < 0.05 and abs(fwd[1.0] - cfg["flight"]["cruise"]) < 0.05
    assert abs(fwd[2.0] - 2 * cfg["flight"]["cruise"]) < 0.1


def test_stop_cancels_a_queued_takeoff():
    cfg = load()
    c = Cord(cfg, None, mode="reflex")
    c.countdown = 0.0
    c.key("t")
    assert c.pending is not None
    c.key("esc")
    cmd, _ = c.tick(sense(flying=False, h=0.05), EYES_CALM, 0.05)
    assert cmd.action is None and c.state == "GROUNDED"


def test_the_flys_compass_steers_the_drone_to_its_goal():
    """compass = true: heading on the EPG neurons, goal on the FC2 neurons, nothing given to PFL3; the drone's
    heading follows the turn command (no obstacles). It turns toward the goal and holds it."""
    from flyfly.brain import Brain
    from flyfly.cord import compass_neurons
    cfg = load()
    cfg["explore"]["compass"] = True
    b = Brain(seed=1)
    ei, ed, fi, fd = compass_neurons(b)
    assert len(ei) == 46 and len(fi) == 92
    for goal_deg in (90.0, -90.0):
        c = Cord(cfg, b, seed=1)
        c.state, c.flight_start, c.why = "FLY", 0.0, "test"
        c.goal_heading, c.next_goal_change = math.radians(goal_deg), 1e9
        psi, errs = 0.0, []
        eyes = dict(fruit=None, exp_L=0.0, exp_C=0.0, exp_R=0.0, blank=False)
        for _ in range(int(8 / 0.05)):
            cmd, info = c.tick(dict(flying=True, yaw=psi, height=1.5), eyes, 0.05)
            assert info["inputs"]["PFL3_L"] == info["inputs"]["PFL3_R"] == 0.0     # the brain does the work
            psi -= math.radians(cmd.yaw_rate) * 0.05
            errs.append(abs(math.degrees((c.goal_heading - psi + math.pi) % (2 * math.pi) - math.pi)))
        assert sum(errs[-40:]) / 40 < 25                                       # last 2 s: near the goal


def test_a_plain_wall_stays_close_while_backing_away_with_blank_memory():
    from flyfly.cord import Command
    eyes = dict(fruit=None, exp_L=0.0, exp_C=0.0, exp_R=0.0, blank=True, blank_L=False, blank_R=False)
    out = {}
    for memory in (False, True):
        cfg = load()
        cfg["loom"]["blank_memory"] = memory
        c = Cord(cfg, None, mode="reflex")
        c.state, c.flight_start = "FLY", 0.0
        c.last_cmd = Command(fwd=0.5)                                  # flying forward: the wall is noticed
        _, info = c.tick(dict(flying=True, yaw=0.0, height=1.2), eyes, 0.05)
        assert max(info["inputs"]["LPLC1_L"], info["inputs"]["LPLC1_R"]) > 0
        c.last_cmd = Command(fwd=-0.05)                                # backing away, the wall still fills the view
        _, info = c.tick(dict(flying=True, yaw=0.0, height=1.2), eyes, 0.05)
        out[memory] = max(info["inputs"]["LPLC1_L"], info["inputs"]["LPLC1_R"])
        _, info = c.tick(dict(flying=True, yaw=0.0, height=1.2), dict(eyes, blank=False), 0.05)
        assert max(info["inputs"]["LPLC1_L"], info["inputs"]["LPLC1_R"]) == 0   # out of view: forgotten
    assert out[False] == 0 and out[True] > 0


# ------------------------------------------------------------------ DJI Neo: what DJI Fly shows
def neo_sense(flying, **kw):
    return dict(sense(flying=flying, h=1.2 if flying else 0.0), home_dist=None, **kw)


def test_neo_take_off_that_did_not_happen_goes_back_to_the_ground():
    c = Cord(load(), None, mode="reflex")
    c.key("t")
    c.tick(neo_sense(False), EYES_CALM, 0.05)
    assert c.state == "TAKEOFF"
    _, info = c.tick(neo_sense(False, takeoff_failed=True), EYES_CALM, 0.05)
    assert c.state == "GROUNDED" and "takeoff_failed" in info["events"]
    c.key("t")                                                     # T works again
    assert c.state == "TAKEOFF"


def test_neo_landed_by_dji_fly_is_not_a_crash_and_does_not_take_off_again():
    cfg = load()
    c = Cord(cfg, None, mode="reflex")
    c.state, c.flight_start = "FLY", 0.0
    _, info = c.tick(neo_sense(False, landed_itself=True), EYES_CALM, 0.05)
    assert c.state == "GROUNDED" and c.why == "landed"
    assert "landed_itself" in info["events"] and "crash" not in info["events"]
    for _ in range(400):                                           # 20 s: no take-off by itself
        cmd, _ = c.tick(neo_sense(False), EYES_CALM, 0.05)
        assert cmd.action is None and c.state == "GROUNDED"


def test_neo_going_home_without_dji_flys_distance_says_it_is_guessing():
    c = Cord(load(), None, mode="reflex")
    c.state, c.flight_start = "FLY", 0.0
    c.tick(neo_sense(True), EYES_CALM, 0.05)                       # DJI Fly shows "- - m"
    c.key("h")
    assert "home_guess" in c.events
    c2 = Cord(load(), None, mode="reflex")                         # not a Neo: no such warning
    c2.state, c2.flight_start = "FLY", 0.0
    c2.tick(sense(), EYES_CALM, 0.05)
    c2.key("h")
    assert "home_guess" not in c2.events


def test_neo_distance_first_read_in_mid_flight_is_used():
    """First flight: DJI Fly's digits are learned 10-20 s in, when the Neo is already away. Before, the distance
    was then ignored for the whole flight; now the way home starts from flyfly's own guess at DJI Fly's distance."""
    from flyfly.cord import Command
    c = Cord(load(), None, mode="reflex")
    c.state, c.flight_start = "FLY", 0.0
    c.x, c.y = 6.0, 2.0                                            # flyfly's own guess so far
    eyes = dict(EYES_CALM, yaw_rate=0.0)
    for _ in range(10):
        c.last_cmd = Command()
        c.tick(dict(sense(yaw=0.0), home_dist=8.0), eyes, 0.05)    # DJI Fly: 8 m from home
    assert c.hbd is not None and not c.hbd_off
    assert abs(math.hypot(c.x, c.y) - 8.0) < 0.3                   # as far as DJI Fly says
    assert abs(math.atan2(c.y, c.x) - math.atan2(2.0, 6.0)) < 0.05  # in the direction flyfly worked out
    c3 = Cord(load(), None, mode="reflex")                         # DJI's home point is elsewhere: not used
    c3.state, c3.flight_start = "FLY", 0.0
    c3.x, c3.y = 1.0, 0.0
    c3.tick(dict(sense(), home_dist=25.0), eyes, 0.05)
    assert c3.hbd_off
