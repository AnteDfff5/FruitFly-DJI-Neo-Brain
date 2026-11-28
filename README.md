# FruitFly-DJI-Neo-Brain

**A real fruit fly brain flies a DJI Neo.** 7,818 neurons from the male fruit fly connectome (MCNS v1.0),
simulated as spiking neurons, look through the drone's camera and decide what to do:

- **explore** like a fly: hold a direction for a while, then pick a new one,
- **steer around** trees and walls,
- **dodge** something coming at it fast (the giant fibre escape),
- **follow a red ball** ("fruit") and go back to exploring when it is gone,
- **land when it wants** (its landing neuron), and
- **fly home** when you press **H**.

```
camera -> eyes (our code) -> fly brain (7,818 spiking neurons) -> nerve cord (our code) -> drone sticks
          red fruit,          LC10, LPLC1, LC4/LPLC2, LPLC4, PFL3   DNa02, DNp06, DNp04,     forward, sideways,
          things growing      -> ... -> descending neurons, TTMn     TTMn, DNp07              up/down, turn
```

The program is called **flyfly**. It also flies a drone in a simulator (Webots) and a Ryze/DJI Tello.

Made by [AnteDfff5](https://github.com/AnteDfff5) together with Claude, Anthropic's AI: the ideas, the drone
and the real flights on one side, much of the code and the simulator testing on the other.

![the flyfly app](docs/app.jpg)

> **Experimental. Read this before you fly.**
> - This is a research toy, not a product. It works well in the simulator; on a real DJI Neo it flies and
>   dodges, but going home and following fruit are still being tested.
> - DJI has no developer kit for the Neo. flyfly moves the on-screen joysticks of the DJI Fly app with
>   simulated fingers. This is not supported by DJI; this project is not affiliated with DJI.
> - **Keep the phone in your hand.** Touch a joystick on the phone and flyfly lets go at once.
> - Fly in an open space, away from people, and follow your local drone rules. You are responsible for
>   your flights.

## Contents

1. [What you need](#1-what-you-need)
2. [Install](#2-install)
3. [Try it without a drone](#3-try-it-without-a-drone)
4. [Set up the DJI Neo (once)](#4-set-up-the-dji-neo-once)
5. [Before every flight](#5-before-every-flight)
6. [Fly](#6-fly)
7. [Settings worth knowing](#7-settings-worth-knowing)
8. [Troubleshooting](#8-troubleshooting)
9. [How it works](#9-how-it-works)
10. [Does the brain do the work?](#10-does-the-brain-do-the-work)
11. [Limits](#11-limits)
12. [Credits and licence](#12-credits-and-licence)

## 1. What you need

- A laptop: Windows, Mac or Linux. The brain needs about 5-10 ms per 50 ms step on one CPU core.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs Python and everything else) and
  [git](https://git-scm.com/downloads).
- For the drone: a **DJI Neo**, an **Android** phone with **DJI Fly**, a USB cable, and `adb`:
  - Windows: `winget install Genymobile.scrcpy` (includes adb)
  - Mac: `brew install --cask android-platform-tools`
  - Linux: `sudo apt install adb`
- For the simulator (optional): [Webots R2025a](https://cyberbotics.com) (free).

## 2. Install

```bash
git clone https://github.com/AnteDfff5/FruitFly-DJI-Neo-Brain.git
cd FruitFly-DJI-Neo-Brain
uv run flyfly check        # ~10 s: checks the brain responds as it should
```

The first `uv run` downloads Python and the packages (about 200 MB). The brain is included
(`brain/mcns_slice.npz`, 2 MB); you never need to download the connectome.

**The app:** double-click **`FlyFly_Program.bat`** (Windows) or **`FlyFly_Program.command`** (Mac), or run
`uv run flyfly app`. Pick a program on the left (Simulator (Webots), DJI Setup, DJI Stick test, DJI Fly (MCNS
brain)) and press **Start**. You see what the fly sees, its brain regions lighting up, the neurons' firing,
and an event box that tells you what it does. Every command below also works from the terminal.

## 3. Try it without a drone

**Your webcam as the fly's eye:**
```bash
uv run flyfly webcam
```
Show it a red ball, swat at it: you see it turn, dodge, land and take off (pretend flight).

**The simulator:** install Webots, then in the app pick "Simulator (Webots)" and press Start (it opens Webots
for you), or open `webots/worlds/forest.wbt` (or `house.wbt`) in Webots and run `uv run flyfly sim`.
In the flyfly window **F** shows/hides a red ball in front of the drone, **S** throws a swatter at it.
If Webots is not in a standard place, set `WEBOTS_HOME` to its folder.

## 4. Set up the DJI Neo (once)

**Phone**
1. Settings → About phone → tap *Build number* 7 times. Then in Developer options turn on **USB debugging**.
   Xiaomi, Redmi, POCO: also turn on **USB debugging (Security settings)** and restart the phone (without it
   flyfly sees the screen but its touches are ignored).
2. Connect the phone to the laptop with the USB cable and allow the computer on the phone.
3. DJI Fly: connect to the Neo, open the camera view, phone in landscape. Keep stick mode 2 (the default),
   gimbal level (0°), flight mode **Normal**.

**flyfly**
1. **DJI Setup** (app) or `uv run flyfly neo --setup`. On the laptop you see the phone's screen; click:
   the centre and edge of each joystick, two corners of the camera picture, then **every DJI Fly button and
   text drawn over the camera picture** (surely the red record button: it looks like a fruit; other drawings
   look like obstacles when the picture moves), ENTER. Then, with the Neo **on the ground**, DJI Fly's
   take-off button and the big "Take Off" button in the window it opens; close that window on the phone,
   ENTER, ENTER to save. The cyan boxes in the last picture are where flyfly reads DJI Fly's numbers.
   DJI Fly shows its joysticks only while the Neo flies: if you do not see them, take off with the phone and
   hover low for the joystick clicks, and land before the take-off button step.
2. **DJI Stick test** (app) or `uv run flyfly neo --test-sticks`, Neo on the ground, **motors off**: each
   joystick knob in DJI Fly must move the way the window says.
3. **Camera angle:** `uv run flyfly neo --camera-angle`. Hold the Neo (motors off) and pan it like a camera
   on a tripod: a quarter turn left in about 2 s, back right, for half a minute, level, with things at least
   3 m away (a big room works). Put the number it prints into `settings.toml` as `hfov_deg`. This matters: the
   Neo gives flyfly no gyro, so turning is measured from the picture, and a wrong angle makes every turn look
   like an obstacle (the drone then sways left and right). Measured on one Neo: 74.
4. **Stick speeds:** fly the Neo yourself with the phone, push the right stick fully forward for a second and
   read the speed DJI Fly shows: that is `full_stick_mps` in `settings.toml` (one Neo in Normal mode: 4.5).
   Same for climbing: `full_stick_up_mps` (1.3). Too high a value makes it fly slower than the fly wants.

## 5. Before every flight

- Phone: **mobile data off**, Xiaomi's **Wi-Fi assistant off** (Settings → Wi-Fi → Additional settings),
  Bluetooth, hotspot and VPN off. The Neo's Wi-Fi has no internet, so phones like to leave it.
- Plug the cable into a **USB 2 port** if you can (USB 3 disturbs 2.4 GHz Wi-Fi), keep the laptop away from
  the phone, and hold the phone with its back toward the Neo.
- **Outdoors, in an open space.** The way home uses the distance DJI Fly shows, which needs GPS (indoors DJI
  Fly shows "- - m"). Among many branches the fly dodges all the time (see
  [obstacles](#7-settings-worth-knowing)).
- Phone control reaches at most 50 m (DJI's limit); the picture freezes first when the Wi-Fi gets weak.

## 6. Fly

In the app pick **DJI Fly (MCNS brain)** and press **Start** (terminal: `uv run flyfly neo`).
The Neo takes off by itself after a 5 s countdown (SPACE cancels), or press **T**.

**First flight:** in the first 10-20 s flyfly learns DJI Fly's digits from the flight timer and says
"flyfly learned DJI Fly's digits" in the event box. From then on it reads the height and the distance from
home off the screen (saved for next time).

| key | app card | what |
|---|---|---|
| T | Take off | take off with DJI Fly's take-off button (only when DJI Fly shows the Neo on the ground) |
| G | Take over | you launched it yourself (by hand or with the phone): flyfly takes the sticks |
| SPACE | Land | land (DJI Fly's land button, only when DJI Fly shows it flying; else the throttle stick held down) |
| H | Go home | fly home / back to exploring |
| ESC | Let go | flyfly lets go of everything: the Neo hovers and you fly it with the phone |
| N | Self-landing | the fly's own landing on/off (off: it explores more) |
| B | Fruit search | follow red things on/off |
| R | Record | video + CSV in `recordings/` |
| M | Sound | sounds on/off |
| Q | | land and quit |

**Touch a joystick on the phone and flyfly lets go**; 1 s after you let go it takes the sticks back.
The speed slider under FLIGHT CONTROLS sets the cruising speed (0 = hover and look around).

**What flyfly checks by itself**
- **Ground or air:** DJI Fly shows its joysticks only in flight, so flyfly looks for them (then the height
  read-out, then the arrow on DJI Fly's take-off button). It never presses DJI Fly's take-off/land button on a
  guess: that one button takes off on the ground and lands in the air.
- **Take-off:** it waits until DJI Fly's take-off window is really open before holding its big button, then
  checks that the Neo flies. If not, it tries once more, then tells you.
- **DJI Fly landed it** (stuck, low battery) or you landed it with the phone: the joysticks disappear, flyfly
  lets go ("DJI Fly shows the Neo landed").
- **Picture frozen** (weak Wi-Fi): the fly hovers until the picture moves again.
- **Going home without a distance** (indoors, or digits not learned yet): it says it is guessing.

**Lesions:** the "Lesion" menu under Brain silences neurons during a flight, to see what the fly can no longer
do. On the Neo: giant fibre (no escape jumps) or landing neuron (never lands by itself); the others could make
it crash and are only offered in the simulator.

## 7. Settings worth knowing

All in `settings.toml` (open it with a text editor; read again at every Start).

| setting | where | default | what |
|---|---|---|---|
| `leash` | `[home]` | 20 | metres from home: it leans back from 60 % of this, turns back at it. `[indoor]`: 8 |
| `cruise` | `[flight]` | 0.7 | cruising speed, m/s (0.5: hardly crashes, explores 30 % less; 0.9: twice the crashes) |
| `obstacle_start` | `[loom]` | 0.6 | how early it avoids things. 0.6 = about 3.3 s before it would hit them (2.3 m at 0.7 m/s); higher = later, calmer among branches, closer calls |
| `min_height` | `[neo_keep]` | 1.3 | lowest height on the Neo, m |
| `hfov_deg`, `full_stick_mps`, `full_stick_up_mps` | `[neo]` | 74, 4.5, 1.3 | measure them for your Neo (section 4) |

`[neo_keep]` holds values only the Neo uses, `[indoor]` values for indoor flight (the app's Indoor switch, or
`--indoor`). To change something only for the Neo, add the line under `[neo_keep]`.

Keep your own copy of changed settings when you update: `git stash`, `git pull`, `git stash pop`.

## 8. Troubleshooting

| what you see | why, and what to do |
|---|---|
| Joystick knobs do not move when flyfly touches | Xiaomi/Redmi/POCO: turn on *USB debugging (Security settings)* and restart the phone. Otherwise run DJI Setup again. |
| "did not see DJI Fly's take-off/land window open" | the tap missed DJI Fly's take-off button: run DJI Setup again. |
| "The Neo did not take off" | DJI Fly refused (look on the phone: a warning, low battery, no GPS?). Press T again, or take off with the phone and press G. |
| It sways left and right | measure the camera angle (section 4); among many branches it really is dodging (raise `obstacle_start` a little, or fly in the open); mark all DJI Fly drawings in DJI Setup. |
| It flies slowly | `full_stick_mps` too high for your flight mode (section 4), or Cine mode. |
| The picture freezes, then it disconnects | weak Wi-Fi: see section 5. The fly hovers while the picture is frozen. |
| It does not find home | needs DJI Fly's distance: outdoors with GPS, and the digits learned (first flight). |
| It does not notice the red ball | it needs a strongly red, round, solid thing, and close: a tennis ball within about 1.8 m, a 20 cm ball within about 5 m. Fruit search on (B)? |
| `git pull` refuses (settings.toml) | `git stash`, `git pull`, `git stash pop` |

To find out what went wrong in a flight, turn on **Record**: `recordings/<time>/flight.csv` has, every 50 ms,
the commands, the neurons' firing, the obstacle signal per side, the turn measured from the picture, the height
and the distance DJI Fly showed.

## 9. How it works

**The fly brain:** spiking neurons (leaky integrate-and-fire), wiring from MCNS v1.0, neuron model and
constants from Shiu et al. 2024 (*Nature*). It makes these decisions:

| decision | neurons the camera drives | neurons we read |
|---|---|---|
| turn toward fruit | LC10a/c/d (small object) | DNa02, same side |
| which side an obstacle is | LPLC1 (approach) | DNp06, same side |
| escape or not | LC4 + LPLC2 (looming) | giant fibre DNp01 -> TTMn jump motor neuron |
| land or not | LPLC4 | DNp07 landing neuron |
| hold the exploring direction / fly home | PFL3 (goal steering) | DNa02, crossed |

Exploring is like real flies ("menotaxis"): a goal direction that changes every 6-15 s; the goal-steering
neurons PFL3 are told whether the goal is left or right, and the brain does the steering. Small random input
to the landing pathway (real neurons are never silent) makes it decide to land now and then.

**Our code** stands in for the fly's optic lobe and flight motor system, which are not simulated:
- `flyfly/eyes.py` finds the red ball and measures how fast the picture grows on the left, centre and right
  (optic flow), after removing the drone's own turning.
- `flyfly/cord.py` turns neuron firing into commands (escape > obstacles > land > home > fruit > explore),
  keeps height and speed, and remembers home.
- `flyfly/neo.py` + `flyfly/phone.py` + `flyfly/hud.py`: the DJI Neo through the phone (mirroring and touches
  with the open-source [scrcpy](https://github.com/Genymobile/scrcpy) phone part, reading DJI Fly's numbers).
- `flyfly/sim.py`, `flyfly/drone.py`: the Webots drone and the Tello.

`tools/make_brain.py` rebuilds the brain file from the public connectome (downloads ~565 MB):
every neuron on a path of at most 3 strong connections from the camera-driven neurons to the ones we read.
`tools/neo_in_sim.py` flies a pretend DJI Neo (pretend phone, same pictures and touches) in the simulator.

## 10. Does the brain do the work?

Automatic 5-minute flights in the simulated forest (trees, saplings, bushes, a swatter every 15-30 s, a red
ball every 25-40 s, then "go home"), same 6 flights each:

| controller | crashes | explored | swats dodged | fruit reached | ended from home |
|---|---|---|---|---|---|
| **fly brain (MCNS)** | **6** | 139 m² | 28 of 66 | **97 %** | 0.6 m |
| no brain (hand-written reflex rules) | 11 | 150 m² | 25 of 66 | 72 % | 0.6 m |
| same neurons, wiring shuffled | 41 | 155 m² | 29 of 66 | 0 % | 13 m |

Shuffled: every neuron keeps how many connections it sends and receives, only the targets are mixed. With
real wiring the fly crashes far less, follows the fruit and finds home; shuffled, it cannot.

Switching neurons off (same flights): the obstacle neurons (DNp06) off: 21 crashes instead of 5, it flies into
trees. The fruit input (LC10) off: fruit reached 54 % instead of 96 %. The giant fibre off: no escape jumps,
crashes unchanged.

![flight paths: fly brain, shuffled wiring, no brain](docs/compare_maps.png)

*Seed 0 flight paths from an earlier run. Left: fly brain. Middle: shuffled wiring. Right: no brain.*

A 2.5-minute flight, camera and live neurons: [docs/forest_flight.mp4](docs/forest_flight.mp4).

Run them yourself (Linux, needs xvfb): `sh tools/run_sim_tests.sh 5 forest "brain shuffled reflex" 0
--no-self-landing`, then `python tools/summarize_results.py`. One flight:
`uv run flyfly sim --test 5 --headless --seed 0` (also `--control shuffled`, `--control reflex`,
`--lesion giant_fibre`). Tests: `uv run pytest`.

## 11. Limits

- The DJI Neo's picture arrives about 0.3-0.5 s late through DJI Fly and the mirroring: it can dodge a slow
  swat, not a fast one.
- Camera only: plain white walls, glass and thin twigs are hard to see. Indoors it still bumps into walls.
- Home is found from DJI Fly's distance plus the turning measured from the picture: expect it back within a
  few metres outdoors; indoors (no distance) it is a rough guess.
- A DJI Fly update can move its buttons or numbers: run DJI Setup again and check the cyan boxes.
- Do not count on DJI's Return-to-Home when the Neo is flown from the phone alone.
- **Tello** (`uv run flyfly drone`, Wi-Fi + Python SDK) is tested against a fake drone and the simulator only.

## 12. Credits and licence

flyfly was made by AnteDfff5 working together with Claude (Anthropic). Its code: MIT licence (`LICENSE`).

- Male CNS connectome v1.0: Janelia FlyEM, Cambridge Connectomics Group, Google Research;
  https://male-cns.janelia.org, CC-BY 4.0 (the brain file and the brain picture are made from it).
  Brain picture colours after the FlyWire Neuropil Guide (flywire.ai).
- Neuron model: Shiu et al. 2024, *A Drosophila computational brain model reveals sensorimotor processing*,
  Nature.
- House world: based on the Webots sample apartment (Cyberbotics, Apache-2.0).
- Phone mirroring and touches: scrcpy server v3.3.4 (Genymobile, Apache-2.0), unmodified, in `third_party/`.

DJI, DJI Neo and DJI Fly are trademarks of SZ DJI Technology Co., Ltd. This project is not affiliated with or
endorsed by DJI.
