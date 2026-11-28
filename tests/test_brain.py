from flyfly.checks import brain_check


def test_brain_responses():
    assert brain_check(verbose=True)


# ---------------------------------------------------------------- labels, lesions, the fly's own compass
import re                                                   # noqa: E402

import numpy as np                                          # noqa: E402

from flyfly.brain import Brain, eye_direction               # noqa: E402


def test_every_neuron_has_its_label():
    b = Brain()
    assert len(b.types) == b.n and len(b.instances) == b.n            # (two MCNS type names contain a comma)
    assert {b.types[i] for i in np.r_[b.groups["GF_L"], b.groups["GF_R"]]} == {"DNp01"}
    assert {b.types[i] for i in b.groups["PFL3_L"]} == {"PFL3"}
    assert len(b.where("EPG")) == 46 and all(b.instances[i].startswith("EPG(") for i in b.where("EPG"))


def test_visual_input_neurons_know_where_they_look():
    b = Brain()
    for g in ("loom_L", "loom_R", "LPLC1_L", "LPLC1_R", "fruit_L", "fruit_R", "landing_L", "landing_R"):
        az, el = eye_direction(b.eye_h1[b.groups[g]], b.eye_h2[b.groups[g]])
        assert np.isfinite(az).all()
        assert az.min() > -20 and az.max() < 170 and az.max() - az.min() > 100     # they tile the eye, front to back
        assert el.min() < -40 and el.max() > 40                                    # ... and bottom to top
    assert np.isnan(b.eye_h1[b.groups["DNa02_L"]]).all()                           # only the eye-input neurons


def _swat(b, seed=100):
    b.seed = seed
    b.reset()
    b.run(100)
    b.set_input("loom_L", 60)
    return b.run(300)


def test_silencing_the_giant_fibre_stops_the_escape_and_nothing_else():
    b = Brain()
    r = _swat(b)
    assert r["TTMn_L"] + r["TTMn_R"] >= 20 and r["GF_L"] > 110               # intact: escape
    b.silence(["GF_L", "GF_R"])
    r2 = _swat(b)
    assert r2["GF_L"] == 0 and r2["GF_R"] == 0
    assert r2["TTMn_L"] + r2["TTMn_R"] < 20                                    # no jump (cord.py needs both)
    assert r2["DNp04_L"] > 200 and abs(r2["DNp06_R"] - r["DNp06_R"]) < 40      # it still sees the threat
    b.silence()                                                                # healed
    r3 = _swat(b)
    assert r3["TTMn_L"] + r3["TTMn_R"] >= 20 and r3["GF_L"] > 110


def test_the_flys_own_compass_circuit_steers_toward_a_goal():
    """Heading as a bump of activity on the compass neurons (EPG), the goal as a bump on the goal neurons (FC2):
    the turn command (DNa02 right minus left) follows sin(heading - goal), computed by the connectome itself
    (EPG and Delta7 -> PFL3 <- FC2, PFL3 -> DNa02). Nothing of this is used for flying yet."""
    b = Brain(seed=3)

    def epg_deg(name):                       # "EPG(PB08)_L4": bridge glomerulus -> where on the compass
        side, k = re.search(r"_([LR])(\d)$", name).groups()
        return 45.0 * (8 - int(k)) if side == "L" else 45.0 * (int(k) - 1)

    def fc2_deg(name):                       # "FC2A_C3_L": fan-shaped body column -> compass direction
        return 45.0 * (8.5 - int(re.search(r"_C(\d+)_", name).group(1)))

    cells = [(i, epg_deg(b.instances[i]), 100.0) for i in b.where("EPG")]
    goal_cells = [(i, fc2_deg(b.instances[i])) for t in ("FC2A", "FC2B", "FC2C") for i in b.where(t)]
    for i, *_ in cells + goal_cells:
        b.groups[f"n{i}"] = np.array([i], np.int32)

    def turn(heading, goal):
        b.reset()
        for i, deg, hz in cells:
            b.set_input(f"n{i}", hz * max(0.0, np.cos(np.radians(deg - heading))))
        for i, deg in goal_cells:
            b.set_input(f"n{i}", 100.0 * max(0.0, np.cos(np.radians(deg - goal))))
        b.run(200)
        r = b.run(1000)
        return r["DNa02_R"] - r["DNa02_L"]

    for goal in (0.0, 135.0):
        assert turn(goal + 90, goal) > 8          # heading 90 deg to the left of the goal: turn right
        assert turn(goal - 90, goal) < -8         # ... to the right of it: turn left
        assert abs(turn(goal, goal)) < 8          # on the goal: no turn


def test_a_healed_neuron_starts_from_rest():
    b = Brain()
    b.silence(["GF_L"])
    b.set_input("loom_L", 80)
    b.run(200)                                     # input piles up on the silenced neuron while it is out
    b.set_input("loom_L", 0)
    b.silence()
    i = b.groups["GF_L"][0]
    assert b.g[i] == 0.0 and b.v[i] == b.v_0 and b.ref[i] == 0
