"""The flyfly app: everything with buttons, no terminal.

    uv run flyfly app        (or double-click "FlyFly_Program" in the flyfly folder)

Left: what to run (simulator; DJI Neo setup, stick test, flight), Start/Stop, and the
MCNS brain + nerve cord, each region in its FlyWire colour, lighting up when its neurons fire.
Middle: what the fly sees. Right: the input and command neurons. Bottom: switches (saved for next time),
commands, and messages. The flying itself runs in its own process (worker.py).
"""
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Listener

import numpy as np
import dearpygui.dearpygui as dpg

from .brain import LESIONS
from .display import ROWS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PREFS_FILE = os.path.join(ROOT, "flyfly_prefs.json")
WORKER_LOG = os.path.join(ROOT, "flyfly_worker.log")      # what the flying program prints outside the app
ERROR_LOG = os.path.join(ROOT, "flyfly_error.log")        # if the app itself cannot start
MODES = [("sim", "Simulator (Webots)"), ("neo_setup", "DJI Setup"), ("neo_sticks", "DJI Stick test"),
         ("neo", "DJI Fly (MCNS brain)")]
CONTROLS = [("brain", "Fly brain (MCNS)")]
WORLDS = [("forest", "Forest"), ("house", "House")]
DEFAULT_PREFS = dict(mode="sim", world="forest", control="brain", self_landing=True, fruit=True, sound=True,
                     record=False, indoor=False, speed=100, open_webots=True, camera=0, phone="")
SWITCHES = [("self_landing", "Self-landing", "N"), ("fruit", "Fruit search", "B"), ("sound", "Sound", "M"),
            ("record", "Record", "R"), ("indoor", "Indoor", "")]
FLIGHT_BUTTONS = [("Take off", "T", "t"), ("Take over", "G", "g"), ("Land", "Space", "space"), ("Go home", "H", "h"),
                  ("Let go", "Esc", "esc")]
SIM_BUTTONS = [("Show fruit", "F", "f"), ("Swat", "S", "s")]
SETUP_BUTTONS = [("Done / next", "Enter", 13), ("Undo", "Backspace", 8), ("Skip", "S", ord("s")),
                 ("Start again", "R", ord("r")), ("Cancel", "Esc", 27)]

W_LEFT, W_RIGHT, H_BOTTOM, H_LOG = 470, 420, 168, 130
CARD_W, CARD_W2, CARD_H, CARD_GAP, EMERG_W, DIV_W = 128, 110, 56, 8, 170, 24   # bottom cards (natural size)
TEX_W, TEX_H = 960, 720                      # middle picture texture (flight view 640x480, phone screen up to 960 wide)
DRONE_ROWS = [[("forward", "d_fwd"), ("sideways", "d_side")], [("up", "d_up"), ("turn", "d_turn")],
              [("home", "d_home"), ("crashes", "d_crash")], [("brain", "d_brain"), ("record", "d_rec")]]
DRONE_BLANK = {tag: f"{'-':>5}    " for row in DRONE_ROWS for _, tag in row}   # before anything runs


def drone_values(f):
    """'To the drone' read-out: every value 9 letters, the number right-aligned in 5 and the unit after it,
    so numbers and units line up in each column (monospace font)."""
    fwd, right, up, yaw = f["cmd"]
    d = f["home"][2]
    return {"d_fwd": f"{fwd:+5.2f} m/s", "d_side": f"{right:+5.2f} m/s", "d_up": f"{up:+5.2f} m/s",
            "d_turn": f"{yaw:+5.0f} \u00b0/s", "d_home": f"{min(d, 999.9):5.1f} m  ",
            "d_crash": f"{'-' if f['crashes'] is None else f['crashes']:>5}    ",
            "d_brain": f"{min(f['compute_ms'], 999):5.0f} ms ", "d_rec": f"{'on' if f['recording'] else 'off':>5}    "}
HEAD_H = 26                                  # heading lines: pills and small buttons this tall
UI_SIZE, TEXT_SIZE = 17, 15                  # buttons, menus, headings / everything else (the title is 30)

# one palette for the whole app: navy surfaces, cyan for the interface, green = senses, orange = commands
BG, PANEL, FRAME, BORDER = (16, 20, 27), (25, 31, 41), (34, 43, 56), (48, 59, 73)
TEXT, DIM, ACCENT = (230, 237, 245), (146, 158, 175), (88, 200, 188)
IN_COL, OUT_COL, DANGER, AMBER = (88, 201, 140), (243, 161, 93), (224, 82, 82), (236, 190, 90)
SEVERITY = {"INFO": ACCENT, "WARN": AMBER, "ERROR": DANGER}
TIPS = {"self_landing": "The fly decides by itself when to land (its landing neuron).",
        "fruit": "Look for red balls (fruit) and follow them.", "sound": "Sounds for take-off, escapes and landing.",
        "record": "Record the camera and brain panel to recordings/.", "indoor": "Lower and slower (from the next Start).",
        "t": "Take off.", "g": "Already in the air (launched by hand): take over the sticks.", "space": "Land now.",
        "h": "Fly home / back to exploring.", "esc": "Emergency: let go at once (the drone hovers or stops).",
        "f": "Simulator: show / hide the red ball.", "s": "Simulator: throw a swatter at the drone."}


def load_prefs():
    p = dict(DEFAULT_PREFS)
    try:
        with open(PREFS_FILE) as f:
            p.update({k: v for k, v in json.load(f).items() if k in DEFAULT_PREFS})
    except (OSError, ValueError):
        pass
    if p["mode"] not in dict(MODES):
        p["mode"] = DEFAULT_PREFS["mode"]
    if p["control"] not in dict(CONTROLS):
        p["control"] = DEFAULT_PREFS["control"]
    return p


def save_prefs(p):
    try:
        with open(PREFS_FILE, "w") as f:
            json.dump(p, f, indent=1)
    except OSError:
        pass


def _font_file(bold=False):
    """The Windows command prompt font (Consolas); on Mac and Linux the nearest monospace font."""
    names = (["consolab.ttf", "Menlo.ttc", "DejaVuSansMono-Bold.ttf", "Courier New Bold.ttf"] if bold else
             ["consola.ttf", "Menlo.ttc", "DejaVuSansMono.ttf", "Courier New.ttf"])
    dirs = [os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"), "/System/Library/Fonts",
            "/System/Library/Fonts/Supplemental", "/Library/Fonts", "/usr/share/fonts/truetype/dejavu",
            "/usr/share/fonts/TTF", "/usr/share/fonts/dejavu"]
    for d in dirs:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    return None


def webots_command(world):
    """The Webots program and the world file to open, or None if Webots is not found."""
    from .sim import _find_webots
    try:
        home = _find_webots()
    except SystemExit:
        return None
    cands = [os.path.join(home, "msys64", "mingw64", "bin", "webotsw.exe"),
             os.path.join(home, "msys64", "mingw64", "bin", "webots.exe"),
             os.path.join(home, "Contents", "MacOS", "webots"), os.path.join(home, "webots")]
    for c in cands:
        if os.path.exists(c):
            return [c, os.path.join(ROOT, "webots", "worlds", f"{world}.wbt")]
    return None


def _parse_row(lab):
    """'IN  fruit (LC10)' -> ('fruit', 'LC10', input?)"""
    text = lab[4:] if lab[:4] in ("IN  ", "OUT ") else lab
    name, _, rest = text.partition(" (")
    return name, rest.rstrip(")"), lab.startswith("IN")


class App:
    def __init__(self):
        self.prefs = load_prefs()
        self.lesion = "none"                               # not saved: the brain is intact at every start of the app
        self.proc = self.conn = None
        self.running_mode = None
        self.stop_asked = None
        self.webots, self.webots_world = None, None
        self.frame = self.screen = None
        self.new_view = False
        self.log_rows = []
        self.scroll_log = 0
        self.log_shown = True
        self.frame_times = []
        self.last_vals = {}
        self.map = None
        self.map_dirty = True
        self.last_map = 0.0
        try:
            from .brainmap import BrainMap
            self.map = BrainMap()
        except Exception as e:
            print("brain map not loaded:", e)
        self.view_buf = np.zeros((TEX_H, TEX_W, 4), np.float32)
        self.view_buf[..., 3] = 1.0
        self.view_size = (640, 480)
        self.view_disp = (640, 480)
        self._placeholder()

    def _placeholder(self):
        """What the middle shows before anything runs: a quiet eye."""
        import cv2
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = FRAME[::-1]
        cv2.circle(img, (320, 240), 46, BORDER[::-1], 2, cv2.LINE_AA)
        cv2.circle(img, (320, 240), 14, BORDER[::-1], -1, cv2.LINE_AA)
        self.view_buf[:480, :640, :3] = img[..., ::-1].astype(np.float32) / 255.0

    # ------------------------------------------------------------------------------------ building
    def build(self):
        dpg.create_context()
        self._fonts()
        self._themes()
        with dpg.texture_registry():
            dpg.add_raw_texture(TEX_W, TEX_H, self.view_buf.ravel(), format=dpg.mvFormat_Float_rgba, tag="tex_view")
            if self.map is not None:
                self.map_buf = self.map.rgba().astype(np.float32)
                dpg.add_raw_texture(self.map.width, self.map.height, self.map_buf.ravel(),
                                    format=dpg.mvFormat_Float_rgba, tag="tex_map")
        with dpg.window(tag="root", no_scrollbar=True):
            with dpg.group(horizontal=True):
                with dpg.child_window(tag="left", width=W_LEFT, height=-H_BOTTOM, border=True,
                                      always_use_window_padding=True, no_scrollbar=True, no_scroll_with_mouse=True):
                    self._left()
                with dpg.child_window(tag="middle", width=-W_RIGHT - 8, height=-H_BOTTOM, border=True,
                                      no_scrollbar=True, always_use_window_padding=True):
                    self._middle()
                with dpg.child_window(tag="right", width=-1, height=-H_BOTTOM, border=True,
                                      always_use_window_padding=True, no_scrollbar=True, no_scroll_with_mouse=True):
                    self._right()
            with dpg.child_window(tag="bottom", height=-1, border=True, no_scrollbar=True,
                                  always_use_window_padding=True):
                self._bottom()
        with dpg.handler_registry():
            dpg.add_key_press_handler(callback=self._on_key)
        with dpg.item_handler_registry(tag="view_clicks"):
            dpg.add_item_clicked_handler(callback=self._on_view_click)
        dpg.bind_item_handler_registry("view_dl", "view_clicks")
        dpg.bind_theme(self.th_global)
        dpg.create_viewport(title="FlyFly", width=1640, height=960,
                            min_width=1280, min_height=780, clear_color=BG + (255,))
        dpg.set_viewport_resize_callback(lambda *a: self._layout())
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.maximize_viewport()                           # open as big as the screen allows
        dpg.set_primary_window("root", True)
        self._show_mode_options()
        self._set_status("IDLE")
        self._layout()
        self._draw_neurons({})
        self._home_arrow(0, 0, 0, 0)

    def _fonts(self):
        """Three text sizes, all in the Windows command prompt font (Consolas, never bold):
        the title (30), buttons/menus/headings (17), everything else (15)."""
        self.font_text = self.font_ui = self.font_ui_bold = self.font_title = None
        reg = _font_file()
        if not reg:
            return
        with dpg.font_registry():                         # symbols (dots, arrows) are included automatically
            self.font_text = dpg.add_font(reg, TEXT_SIZE)
            self.font_ui = dpg.add_font(reg, UI_SIZE)
            self.font_title = dpg.add_font(reg, 30)
        self.font_ui_bold = self.font_ui
        dpg.bind_font(self.font_text)

    def _ui(self, item, bold=False):
        """Buttons, menus and headings use the middle text size."""
        f = self.font_ui_bold if bold else self.font_ui
        if f:
            dpg.bind_item_font(item, f)
        return item

    def _themes(self):
        def lighter(c, k=1.18):
            return tuple(min(255, int(v * k + 6)) for v in c)

        def tint(c, k=0.22):                              # a dark background tinted with colour c
            return tuple(int(PANEL[i] * (1 - k) + c[i] * k) for i in range(3))

        with dpg.theme() as self.th_global:
            with dpg.theme_component(dpg.mvAll):
                for col, val in [(dpg.mvThemeCol_WindowBg, BG), (dpg.mvThemeCol_ChildBg, PANEL),
                                 (dpg.mvThemeCol_FrameBg, FRAME), (dpg.mvThemeCol_FrameBgHovered, lighter(FRAME)),
                                 (dpg.mvThemeCol_FrameBgActive, lighter(FRAME, 1.3)),
                                 (dpg.mvThemeCol_Button, FRAME), (dpg.mvThemeCol_ButtonHovered, lighter(FRAME)),
                                 (dpg.mvThemeCol_ButtonActive, lighter(FRAME, 1.35)), (dpg.mvThemeCol_Text, TEXT),
                                 (dpg.mvThemeCol_TextDisabled, DIM), (dpg.mvThemeCol_PopupBg, FRAME),
                                 (dpg.mvThemeCol_Header, lighter(FRAME, 1.3)), (dpg.mvThemeCol_HeaderHovered, lighter(FRAME, 1.3)),
                                 (dpg.mvThemeCol_HeaderActive, lighter(FRAME, 1.45)), (dpg.mvThemeCol_CheckMark, ACCENT),
                                 (dpg.mvThemeCol_SliderGrab, ACCENT), (dpg.mvThemeCol_SliderGrabActive, lighter(ACCENT)),
                                 (dpg.mvThemeCol_Border, BORDER), (dpg.mvThemeCol_ScrollbarBg, PANEL),
                                 (dpg.mvThemeCol_ScrollbarGrab, BORDER), (dpg.mvThemeCol_Separator, BORDER),
                                 (dpg.mvThemeCol_TableRowBg, PANEL), (dpg.mvThemeCol_TableRowBgAlt, PANEL)]:
                    dpg.add_theme_color(col, val)
                for st, val in [(dpg.mvStyleVar_FrameRounding, 6), (dpg.mvStyleVar_ChildRounding, 0),
                                (dpg.mvStyleVar_GrabRounding, 6), (dpg.mvStyleVar_WindowPadding, (16, 12)),
                                (dpg.mvStyleVar_FramePadding, (10, 7)), (dpg.mvStyleVar_ItemSpacing, (8, 8)),
                                (dpg.mvStyleVar_PopupRounding, 6), (dpg.mvStyleVar_PopupBorderSize, 0),
                                (dpg.mvStyleVar_ChildBorderSize, 1), (dpg.mvStyleVar_FrameBorderSize, 1),
                                (dpg.mvStyleVar_ScrollbarSize, 10), (dpg.mvStyleVar_ScrollbarRounding, 5),
                                (dpg.mvStyleVar_GrabMinSize, 14)]:
                    if isinstance(val, tuple):
                        dpg.add_theme_style(st, *val)
                    else:
                        dpg.add_theme_style(st, val)

        def button_theme(c, text=TEXT, border=BORDER, hover=True, pad=None, rounding=None, card=False):
            with dpg.theme() as th:
                with dpg.theme_component(dpg.mvButton):
                    dpg.add_theme_color(dpg.mvThemeCol_Button, c)
                    dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, lighter(c) if hover else c)
                    dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, lighter(c, 1.35) if hover else c)
                    dpg.add_theme_color(dpg.mvThemeCol_Text, text)
                    dpg.add_theme_color(dpg.mvThemeCol_Border, border)
                    if pad:
                        dpg.add_theme_style(dpg.mvStyleVar_FramePadding, *pad)
                    if rounding is not None:
                        dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, rounding)
                    if card:                              # cards: text at the left, like the design
                        dpg.add_theme_style(dpg.mvStyleVar_ButtonTextAlign, 0.0, 0.5)
            return th
        self.th_header = button_theme(FRAME, DIM, FRAME, hover=False)
        self.th_start = button_theme(ACCENT, BG, ACCENT)
        self.th_stop = button_theme(DANGER, (255, 255, 255), DANGER)
        # the bottom cards (design: "autonomous behaviour", "flight controls", "emergency controls")
        self.th_on = button_theme(tint(IN_COL, 0.30), TEXT, tint(IN_COL, 0.45), pad=(12, 8), rounding=10, card=True)
        self.th_off = button_theme(FRAME, DIM, BORDER, pad=(12, 8), rounding=10, card=True)
        self.th_card = button_theme(FRAME, TEXT, BORDER, pad=(12, 8), rounding=10, card=True)
        self.th_danger = button_theme((150, 50, 56), (255, 240, 240), (178, 62, 66), pad=(16, 8), rounding=10,
                                      card=True)
        pills = (("INFO", IN_COL), ("WARN", OUT_COL), ("ERROR", DANGER), ("LIVE", IN_COL), ("IDLE", DIM),
                 ("STARTING", AMBER), ("STOPPING", AMBER), ("SETUP", ACCENT))
        self.th_pill = {k: button_theme(tint(c, 0.22), c, tint(c, 0.22), hover=False, pad=(10, 1), rounding=11)
                        for k, c in pills}
        with dpg.theme() as self.th_combo:                # dropdown: the arrow box blends into the field
            with dpg.theme_component(dpg.mvCombo):
                dpg.add_theme_color(dpg.mvThemeCol_Button, FRAME)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, lighter(FRAME))
                dpg.add_theme_color(dpg.mvThemeCol_Text, TEXT)
        with dpg.theme() as self.th_slider:               # speed: a slim bar with a round grab
            with dpg.theme_component(dpg.mvSliderInt):
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 4, 3)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_GrabMinSize, 18)
                dpg.add_theme_color(dpg.mvThemeCol_FrameBg, FRAME)
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, FRAME)
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, FRAME)
        with dpg.theme() as self.th_title:                # headings: flat, no box, text at the left
            with dpg.theme_component(dpg.mvButton):
                for c in (dpg.mvThemeCol_Button, dpg.mvThemeCol_ButtonHovered, dpg.mvThemeCol_ButtonActive,
                          dpg.mvThemeCol_Border):
                    dpg.add_theme_color(c, (0, 0, 0, 0))
                dpg.add_theme_color(dpg.mvThemeCol_Text, TEXT)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0)
                dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 0)
                dpg.add_theme_style(dpg.mvStyleVar_ButtonTextAlign, 0.0, 0.5)
        with dpg.theme() as self.th_tip:                  # hover bubbles: rounded, like the cards
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_PopupRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 12, 8)
                dpg.add_theme_style(dpg.mvStyleVar_WindowBorderSize, 1)
                dpg.add_theme_color(dpg.mvThemeCol_PopupBg, FRAME)
                dpg.add_theme_color(dpg.mvThemeCol_Border, BORDER)
        with dpg.theme() as self.th_left:                 # left panel: a little tighter
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 6)
        with dpg.theme() as self.th_table:                # read-out table: rows close together
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_CellPadding, 3, 3)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 0)
        with dpg.theme() as self.th_lines:                # read-out lines close together
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 0)
        with dpg.theme() as self.th_log:                  # event console
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 10, 6)
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, BG)

    def _pill(self, label, kind, tag=None, width=0, height=HEAD_H):
        b = dpg.add_button(label=label, width=width, height=height, tag=tag or 0)
        dpg.bind_item_theme(b, self.th_pill[kind])
        return b

    def _section(self, title, tag, right_items=None, title_tag=None):
        """A heading line, always HEAD_H tall: TITLE at the left, centred on the same line as the pills and
        buttons that _align pushes to the right edge."""
        with dpg.group(horizontal=right_items is not None, tag=f"{tag}_head"):   # one item: a plain group
            # the title is a flat button of the pills' height: its text is centred on the same line as theirs
            b = dpg.add_button(label=title, height=HEAD_H, **({"tag": title_tag} if title_tag else {}))
            dpg.bind_item_theme(b, self.th_title)
            self._ui(b)
            if right_items is not None:                    # (a spacer at the end of a row would make it taller)
                dpg.add_spacer(width=10, tag=f"{tag}_sp")
                right_items()
        return f"{tag}_head"

    def _left(self):
        dpg.bind_item_theme("left", self.th_left)
        with dpg.group(horizontal=True):
            t = dpg.add_text("FlyFly")
            if self.font_title:
                dpg.bind_item_font(t, self.font_title)
            with dpg.group():
                dpg.add_spacer(height=10)
                dpg.add_text("fruit fly brain flies a drone", color=DIM)
        dpg.add_spacer(height=2)
        with dpg.table(header_row=False, borders_innerH=False, borders_outerH=False, borders_innerV=False,
                       borders_outerV=False):
            dpg.add_table_column(width_fixed=True, init_width_or_weight=70)
            dpg.add_table_column(width_stretch=True)
            with dpg.table_row():
                dpg.add_text("Program", color=DIM)
                self._combo(dpg.add_combo([m[1] for m in MODES], tag="mode", width=-1,
                                          default_value=dict(MODES)[self.prefs["mode"]], callback=self._on_mode))
            with dpg.table_row(tag="row_world"):
                dpg.add_text("World", color=DIM)
                with dpg.group(horizontal=True):
                    self._combo(dpg.add_combo([w[1] for w in WORLDS], tag="world", width=120,
                                              default_value=dict(WORLDS)[self.prefs["world"]],
                                              callback=lambda s, v: self._set("world", {b: a for a, b in WORLDS}[v])))
                    self._ui(dpg.add_checkbox(label="open Webots for me", tag="open_webots",
                                              default_value=self.prefs["open_webots"],
                                              callback=lambda s, v: self._set("open_webots", v)))
            with dpg.table_row(tag="row_control"):
                dpg.add_text("Brain", color=DIM)
                self._combo(dpg.add_combo([c[1] for c in CONTROLS], tag="control", width=-1,
                                          default_value=dict(CONTROLS)[self.prefs["control"]],
                                          callback=lambda s, v: self._set("control", {b: a for a, b in CONTROLS}[v])))
            with dpg.table_row(tag="row_lesion"):
                dpg.add_text("Lesion", color=DIM)
                self._combo(dpg.add_combo([LESIONS["none"][0]], tag="lesion", width=-1, default_value=LESIONS["none"][0],
                                          callback=self._on_lesion))
        self._tip("lesion", "Silence some neurons and see what the fly can no longer do. Works during a flight.\n"
                            "Not saved: every start of the app begins with the brain intact.")
        dpg.add_button(label="Start", tag="start", width=-1, height=42, callback=self._on_start)
        dpg.bind_item_theme("start", self.th_start)
        self._ui("start")
        self._tip("start", "Start or stop the program chosen above (Q stops too).")
        dpg.add_spacer(height=2)
        with dpg.group(horizontal=True):
            self._ui(dpg.add_text("MCNS CONNECTOME"))
            dpg.add_text("brain + nerve cord", color=DIM, tag="map_caption")
        if self.map is not None:
            w = W_LEFT - 76
            dpg.add_image("tex_map", tag="map_img", width=w, height=int(w * self.map.height / self.map.width))
            items = self.map.legend()
            cw = 0.55 * TEXT_SIZE                          # Consolas: every letter is this wide
            colw = int(max(len(n) for n, _, _ in items[0::2]) * cw + 44)
            self.legend_w = int(colw + max(len(n) for n, _, _ in items[1::2]) * cw + 22)
            rows, rowh = (len(items) + 1) // 2, 20
            with dpg.group(tag="legend_grp"):
                with dpg.drawlist(width=self.legend_w, height=rows * rowh + 4, tag="legend"):
                    for k, (name, col, used) in enumerate(items):
                        x, y = (k % 2) * colw, (k // 2) * rowh + 2
                        c = tuple(int(255 * v) for v in col) + (255,)
                        if not used:
                            c = tuple(v // 2 for v in c[:3]) + (255,)
                        dpg.draw_rectangle((x, y + 3), (x + 12, y + 15), color=c, fill=c, rounding=3)
                        dpg.draw_text((x + 20, y + 1), name, color=TEXT + (255,), size=TEXT_SIZE)
        else:
            dpg.add_text("(brain/mcns_map.npz missing: run tools/make_brain_map.py)", color=DIM, wrap=W_LEFT - 30)

    def _combo(self, item):
        self._ui(item)
        dpg.bind_item_theme(item, self.th_combo)
        return item

    def _tip(self, item, text):
        with dpg.tooltip(item) as tip:
            dpg.add_text(text)
        dpg.bind_item_theme(tip, self.th_tip)

    def _middle(self):
        with dpg.group(horizontal=True, tag="state_grp"):
            self._ui(dpg.add_text("Ready", tag="state"))
            dpg.add_text("", tag="status", color=AMBER)
        dpg.add_text("", tag="prompt", color=AMBER, wrap=0)
        with dpg.group(tag="view_grp"):
            with dpg.drawlist(width=640, height=480, tag="view_dl"):
                dpg.draw_image("tex_view", (0, 0), (640, 480), uv_max=(640 / TEX_W, 480 / TEX_H), tag="view_draw")
                with dpg.draw_layer(tag="view_overlay"):
                    pass
        dpg.add_spacer(height=2)

        def right():
            self._pill("IDLE", "IDLE", tag="log_pill")
            dpg.add_spacer(width=4)
            b = dpg.add_button(label="hide", tag="log_toggle", width=70, height=HEAD_H, callback=self._toggle_log)
            self._tip(b, "Hide or show the event console (more room for the picture).")
        self._section("SIMULATION EVENTS", "log", right)
        with dpg.child_window(tag="log", width=-1, height=-1, border=True, always_use_window_padding=True):
            pass
        dpg.bind_item_theme("log", self.th_log)

    def _right(self):
        self._section("NEURAL ACTIVITY", "neur", lambda: self._pill("IDLE", "IDLE", tag="neur_pill"))
        self.neur_w = W_RIGHT - 34
        self.n_in = sum(1 for r in ROWS if r[0].startswith("IN"))
        self.row_h = 36
        self.neur_h = 56 + 2 * 24 + 12 + len(ROWS) * self.row_h
        with dpg.drawlist(width=self.neur_w, height=self.neur_h, tag="neur_dl"):
            pass
        dpg.add_spacer(height=2)
        with dpg.group(tag="drone_block"):
            self._ui(dpg.add_text("TO THE DRONE"))
            with dpg.group(horizontal=True):
                # two columns of name + value: names white like the neuron names, values grey
                with dpg.table(header_row=False, borders_innerH=False, borders_outerH=False, borders_innerV=False,
                               borders_outerV=False, policy=dpg.mvTable_SizingFixedFit, tag="drone_table",
                               width=self.neur_w - 64):              # room for the compass beside it
                    for _ in range(4):                     # columns fit their text; the values always have
                        dpg.add_table_column()             # the same number of letters, so nothing jumps
                    for row in DRONE_ROWS:
                        with dpg.table_row():
                            for name, tag in row:
                                dpg.add_text(name, color=TEXT)
                                dpg.add_text(DRONE_BLANK[tag], tag=tag, color=DIM)
                dpg.bind_item_theme("drone_table", self.th_table)
                with dpg.drawlist(width=56, height=74, tag="home_arrow"):
                    pass

    def _bottom(self):
        """Like the design: AUTONOMOUS BEHAVIOR (switch cards) | FLIGHT CONTROLS (command cards, speed under
        them) | EMERGENCY CONTROLS (let go)."""
        with dpg.group(horizontal=True, tag="bottom_row", horizontal_spacing=0):
            with dpg.group(tag="col_auto"):
                self._section("AUTONOMOUS BEHAVIOR", "auto", lambda: self._pill("IDLE", "IDLE", tag="auto_pill"))
                dpg.add_spacer(height=0)                   # same gap under the heading as the other two groups
                with dpg.group(horizontal=True, horizontal_spacing=CARD_GAP):
                    for key, label, hot in SWITCHES:
                        b = dpg.add_button(tag=f"sw_{key}", width=CARD_W, height=CARD_H,
                                           callback=lambda s, a, u: self._toggle(u), user_data=key)
                        self._tip(b, TIPS[key] + (f"  Key: {hot}" if hot else ""))
            self._divider("div1")
            with dpg.group(tag="col_flight"):
                self._section("FLIGHT CONTROLS", "flight", title_tag="flight_title")
                with dpg.group(horizontal=True, horizontal_spacing=CARD_GAP, tag="row_flight"):
                    for label, hot, key in [b for b in FLIGHT_BUTTONS if b[2] != "esc"] + SIM_BUTTONS:
                        b = dpg.add_button(label=f"{label}\n[{hot}]", width=CARD_W2, height=CARD_H, tag=f"cmd_{key}",
                                           callback=lambda s, a, u: self._send(("key", u)), user_data=key)
                        dpg.bind_item_theme(b, self.th_card)
                        self._tip(b, TIPS[key])
                with dpg.group(horizontal=True, horizontal_spacing=CARD_GAP, tag="row_setup", show=False):
                    for label, hot, code in [b for b in SETUP_BUTTONS if b[2] != 27]:
                        b = dpg.add_button(label=f"{label}\n[{hot}]", width=CARD_W, height=CARD_H,
                                           callback=lambda s, a, u: self._send(("setup_key", u)), user_data=code)
                        dpg.bind_item_theme(b, self.th_card)
                with dpg.group(horizontal=True, tag="speed_row"):
                    self._ui(dpg.add_text("Speed"))
                    s = dpg.add_slider_int(tag="speed", width=300, min_value=0, max_value=200,
                                           default_value=int(self.prefs["speed"]), format="", callback=self._on_speed)
                    dpg.bind_item_theme(s, self.th_slider)
                    self._tip(s, "Cruising speed, % of the setting (0 = hover and look around). Escapes stay full.")
                    self._ui(dpg.add_text(f"{int(self.prefs['speed'])}%", tag="speed_val"))
            self._divider("div2")
            with dpg.group(tag="col_emerg"):
                self._section("EMERGENCY CONTROLS", "emerg")
                b = dpg.add_button(label="LET GO\n[Esc]", tag="cmd_esc", width=EMERG_W, height=CARD_H + 34,
                                   callback=self._on_emergency)
                dpg.bind_item_theme(b, self.th_danger)
                self._tip(b, TIPS["esc"])
        for key, label, hot in SWITCHES:
            self._paint_switch(key)
        self._ui("bottom_row")

    def _divider(self, tag):
        with dpg.drawlist(width=DIV_W, height=CARD_H + 64, tag=tag):
            dpg.draw_line((DIV_W / 2, 6), (DIV_W / 2, CARD_H + 60), color=BORDER, thickness=1)

    def _fit_bottom(self):
        """Cards shrink a little on narrow windows so the three groups always fit."""
        bw = dpg.get_item_rect_size("bottom")[0] - 34
        if bw <= 0:
            return
        n_flight = len(FLIGHT_BUTTONS) - 1 + (len(SIM_BUTTONS) if self.prefs["mode"] == "sim" else 0)
        natural = 5 * CARD_W + 4 * CARD_GAP + n_flight * CARD_W2 + (n_flight - 1) * CARD_GAP + 2 * DIV_W + EMERG_W
        k = min(1.0, bw / natural)
        if abs(k - getattr(self, "card_k", 1.0)) < 0.005:
            return
        self.card_k = k
        for key, _, _ in SWITCHES:
            dpg.configure_item(f"sw_{key}", width=int(CARD_W * k))
        for _, _, key in [b for b in FLIGHT_BUTTONS if b[2] != "esc"] + SIM_BUTTONS:
            dpg.configure_item(f"cmd_{key}", width=int(CARD_W2 * k))
        dpg.configure_item("cmd_esc", width=int(EMERG_W * k))

    def _on_speed(self, sender, value):
        self._set("speed", int(value), send=True)
        dpg.set_value("speed_val", f"{int(value)}%")

    def _on_emergency(self):
        if self.running_mode in ("neo_setup", "neo_sticks"):
            self._send(("setup_key", 27))                 # in the setup: cancel
        else:
            self._send(("key", "esc"))

    def _fit_left(self):
        """The brain picture takes the room the left panel has left (no scrolling, any window size), centred."""
        if self.map is None or not dpg.does_item_exist("map_img"):
            return
        panel_w, panel_h = dpg.get_item_rect_size("left")
        top = dpg.get_item_pos("map_img")[1]                     # inside the left panel
        legend_h = dpg.get_item_rect_size("legend")[1]
        if panel_h <= 0 or legend_h <= 0:
            return
        inner = panel_w - 32
        h = panel_h - top - legend_h - 26
        w = int(min(inner, max(120, h) * self.map.width / self.map.height))
        if abs(dpg.get_item_width("map_img") - w) > 2:
            dpg.configure_item("map_img", width=w, height=int(w * self.map.height / self.map.width))
        self._indent("map_img", (inner - w) / 2)
        self._indent("legend_grp", (inner - self.legend_w) / 2)

    def _indent(self, item, x):
        x = max(0, int(x))
        if abs(dpg.get_item_configuration(item).get("indent", 0) - x) > 1:
            dpg.configure_item(item, indent=x)

    def _align(self, tag, width):
        """Push the right part of a heading (pills, buttons) to the right edge of `width`."""
        head, sp = f"{tag}_head", f"{tag}_sp"
        if not dpg.does_item_exist(head) or not dpg.is_item_shown(head):
            return
        w = dpg.get_item_rect_size(head)[0]
        if w <= 0:
            return
        cur = dpg.get_item_width(sp)
        new = max(10, int(cur + width - w))
        if abs(new - cur) > 1:
            dpg.configure_item(sp, width=new)

    def _center_bottom(self):
        """Centre the bottom groups, the picture and the state line; headings' pills at the right edge."""
        self._fit_bottom()
        bw = dpg.get_item_rect_size("bottom")[0] - 34
        rw = dpg.get_item_rect_size("bottom_row")[0]
        if rw > 0:
            self._indent("bottom_row", (bw - rw) / 2)
        fw = dpg.get_item_rect_size("row_flight" if dpg.is_item_shown("row_flight") else "row_setup")[0]
        if fw > 0:                                         # the speed slider as wide as the cards above it
            sw = int(fw - dpg.get_item_rect_size("speed_row")[0] + dpg.get_item_width("speed"))
            if abs(sw - dpg.get_item_width("speed")) > 1 and sw > 60:
                dpg.configure_item("speed", width=sw)
        mid = dpg.get_item_rect_size("middle")[0] - 34
        self._indent("view_grp", (mid - self.view_disp[0]) / 2)
        sw = dpg.get_item_rect_size("state_grp")[0]
        if sw > 0:
            self._indent("state_grp", (mid - sw) / 2)
        self._align("log", mid)
        self._align("neur", dpg.get_item_rect_size("right")[0] - 34)
        cards = sum(dpg.get_item_width(f"sw_{k}") for k, _, _ in SWITCHES) + 4 * CARD_GAP
        self._align("auto", cards)

    # ------------------------------------------------------------------------------------ layout
    def _layout(self):
        vw, vh = dpg.get_viewport_client_width(), dpg.get_viewport_client_height()
        avail_w = max(320, vw - W_LEFT - W_RIGHT - 80)
        log_h = H_LOG if self.log_shown else 0
        avail_h = max(200, vh - H_BOTTOM - log_h - 110 - (40 if dpg.get_value("prompt") else 0))
        w, h = self.view_size
        s = min(avail_w / w, avail_h / h)
        dw, dh = int(w * s), int(h * s)
        self.view_disp = (dw, dh)
        dpg.configure_item("view_dl", width=dw, height=dh)
        dpg.configure_item("view_draw", pmin=(0, 0), pmax=(dw, dh), uv_max=(w / TEX_W, h / TEX_H))
        dpg.configure_item("prompt", wrap=int(avail_w))
        dpg.configure_item("log", show=self.log_shown)
        self._draw_overlay()

    def _toggle_log(self):
        self.log_shown = not self.log_shown
        dpg.configure_item("log_toggle", label="hide" if self.log_shown else "show")
        self._layout()

    def _show_mode_options(self):
        m = self.prefs["mode"]
        dpg.configure_item("row_world", show=m == "sim")
        dpg.configure_item("row_control", show=m in ("sim", "neo"))
        dpg.configure_item("row_lesion", show=m in ("sim", "neo"))
        keys = self._lesion_choices()
        if self.lesion not in keys:
            self.lesion = "none"
        dpg.configure_item("lesion", items=[LESIONS[k][0] for k in keys])
        dpg.set_value("lesion", LESIONS[self.lesion][0])
        setup = m in ("neo_setup", "neo_sticks")
        dpg.configure_item("row_setup", show=setup)
        dpg.configure_item("row_flight", show=not setup)
        dpg.configure_item("speed_row", show=not setup)
        dpg.configure_item("flight_title", label="SETUP" if setup else "FLIGHT CONTROLS")
        dpg.configure_item("cmd_esc", label="CANCEL\n[Esc]" if setup else "LET GO\n[Esc]")
        for _, _, key in SIM_BUTTONS:
            dpg.configure_item(f"cmd_{key}", show=m == "sim")
        self.card_k = -1.0                                 # re-fit the cards for this program

    def _paint_switch(self, key):
        on = bool(self.prefs[key])
        label = dict((k, l) for k, l, _ in SWITCHES)[key]
        state = "\u25cf Enabled" if on else "\u25cb Disabled"          # the key is in the tooltip
        dpg.configure_item(f"sw_{key}", label=f"{label}\n{state}")
        dpg.bind_item_theme(f"sw_{key}", self.th_on if on else self.th_off)

    def _set_status(self, kind):
        """The status pills: events (RUNNING), neural activity (LIVE DATA), autonomous behaviour (ACTIVE)."""
        live = kind == "LIVE"
        labels = {"log_pill": {"LIVE": "RUNNING"}.get(kind, kind),
                  "neur_pill": "LIVE DATA" if live else "IDLE",
                  "auto_pill": "ACTIVE" if live else "IDLE"}
        for tag, label in labels.items():
            dpg.configure_item(tag, label=label)
            dpg.bind_item_theme(tag, self.th_pill[kind if tag == "log_pill" else ("LIVE" if live else "IDLE")])
        self.status_kind = kind

    # ------------------------------------------------------------------------------------ actions
    def _set(self, key, value, send=False):
        self.prefs[key] = value
        save_prefs(self.prefs)
        if send:
            self._send(("prefs", {key: value}))

    def _toggle(self, key):
        self._set(key, not self.prefs[key], send=True)
        self._paint_switch(key)
        if key == "indoor" and self.running_mode:
            self.log("Indoor applies from the next Start.", "WARN")

    def _lesion_choices(self):
        """Simulator: every lesion. DJI Neo: only those that cannot make it crash."""
        return [k for k, (_, _, safe) in LESIONS.items() if safe or self.prefs["mode"] == "sim"]

    def _on_lesion(self, sender, value):
        self.lesion = {v[0]: k for k, v in LESIONS.items()}[value]
        self._send(("prefs", {"lesion": self.lesion}))

    def _on_mode(self, sender, value):
        self._set("mode", {b: a for a, b in MODES}[value])
        self._show_mode_options()

    def _send(self, msg):
        if self.conn is not None:
            try:
                self.conn.send(msg)
            except (BrokenPipeError, EOFError, OSError):
                pass

    def _on_key(self, sender, key):
        k = {getattr(dpg, "mvKey_" + n, None): n.lower() for n in "TGHNBMRQFS"}
        k.update({getattr(dpg, "mvKey_Spacebar", None): "space", getattr(dpg, "mvKey_Escape", None): "esc",
                  getattr(dpg, "mvKey_Return", None): "enter", getattr(dpg, "mvKey_Back", None): "backspace"})
        name = k.get(key)
        if name is None:
            return
        # a key held down repeats: a switch (N, B, M, R, H, F, S) must not flip back and forth
        now = time.time()
        last, self._last_key = getattr(self, "_last_key", (None, 0.0)), (name, now)
        if name not in ("esc", "space") and last[0] == name and now - last[1] < 0.4:
            return
        if self.running_mode in ("neo_setup", "neo_sticks"):
            code = {"enter": 13, "backspace": 8, "esc": 27, "s": ord("s"), "r": ord("r"), "q": 27}.get(name)
            if code is not None:
                self._send(("setup_key", code))
            return
        sw = {"n": "self_landing", "b": "fruit", "m": "sound", "r": "record"}
        if name in sw:
            self._toggle(sw[name])
        elif name == "q":
            self._stop()
        elif name in ("t", "g", "space", "h", "esc", "f", "s"):
            self._send(("key", name))

    def _on_view_click(self, sender, app_data):
        if self.running_mode not in ("neo_setup", "neo_sticks") or self.screen is None:
            return
        mx, my = dpg.get_mouse_pos(local=False)
        x0, y0 = dpg.get_item_rect_min("view_dl")
        dw, dh = self.view_disp
        w, h = self.view_size
        x, y = (mx - x0) / max(dw, 1) * w, (my - y0) / max(dh, 1) * h
        if 0 <= x < w and 0 <= y < h:
            self._send(("click", float(x), float(y)))

    def _on_start(self):
        if self.running_mode is not None:
            self._stop()
            return
        mode = self.prefs["mode"]
        if mode == "sim" and self.prefs["open_webots"]:
            self._open_webots()
        opts = dict(prefs=dict(self.prefs), control=self.prefs["control"], camera=self.prefs["camera"],
                    phone=self.prefs["phone"] or None, lesion=self.lesion)
        # the worker is a plain `python -m flyfly.worker` that connects back over a private local link
        key = secrets.token_bytes(16)
        self.listener = Listener(("127.0.0.1", 0), authkey=key)
        self.conn = None
        flags = 0x08000000 if sys.platform == "win32" else 0          # no console window on Windows
        try:
            self.worker_out = open(WORKER_LOG, "w")
        except OSError:
            self.worker_out = None
        try:
            self.proc = subprocess.Popen([sys.executable, "-m", "flyfly.worker", str(self.listener.address[1]),
                                          key.hex(), mode, json.dumps(opts)], cwd=ROOT, creationflags=flags,
                                         stdout=self.worker_out, stderr=self.worker_out, stdin=subprocess.DEVNULL)
        except OSError as e:
            self.log(f"could not start the program: {e}", "ERROR")
            self.listener.close()
            self.listener = self.proc = None
            return

        def accept(listener=self.listener):
            try:
                self.conn = listener.accept()
            except OSError:
                pass
        threading.Thread(target=accept, daemon=True).start()
        self.running_mode, self.stop_asked = mode, None
        self.screen = self.frame = None
        self.frame_times = []
        dpg.configure_item("start", label="Stop")
        dpg.bind_item_theme("start", self.th_stop)
        dpg.configure_item("mode", enabled=False)
        self._set_status("STARTING")
        self.log(f"start: {dict(MODES)[mode]}")

    def _open_webots(self):
        world = self.prefs["world"]
        if self.webots is not None and self.webots.poll() is None:
            if self.webots_world == world:
                return
            self.webots.terminate()                       # other world: reopen
            time.sleep(1.0)
        cmd = webots_command(world)
        if cmd is None:
            self.log("Webots not found. Install Webots R2025a, or open the world yourself and untick "
                     "'open Webots for me'.", "ERROR")
            return
        self.log("opening Webots: " + os.path.basename(cmd[1]))
        # --batch: no pop-up windows; --mode=realtime: running, even if Webots was last left paused
        self.webots = subprocess.Popen([cmd[0], "--batch", "--mode=realtime", cmd[1]], cwd=ROOT)
        self.webots_world = world

    def _stop(self):
        if self.running_mode is None:
            return
        if self.running_mode in ("neo_setup", "neo_sticks"):
            self._send(("setup_key", 27))
        else:
            self._send(("key", "q"))                      # lands first if flying
        self.stop_asked = time.time()
        dpg.configure_item("start", label="Stopping...")
        self._set_status("STOPPING")

    def _worker_output(self, lines=8):
        """The last lines the flying program printed outside the app (errors while starting)."""
        try:
            with open(WORKER_LOG, errors="replace") as f:
                return [ln.rstrip() for ln in f.read().splitlines() if ln.strip()][-lines:]
        except OSError:
            return []

    def _finished(self, show_output=False):
        code = None
        if self.proc is not None:
            try:
                code = self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
        if getattr(self, "worker_out", None) is not None:
            self.worker_out.close()
            self.worker_out = None
        if show_output or code not in (None, 0):            # it failed: show why
            for ln in self._worker_output():
                self.log(ln, "ERROR")
        if getattr(self, "listener", None) is not None:
            self.listener.close()
            self.listener = None
        self.proc = self.conn = None
        self.running_mode = None
        self.frame = self.screen = None
        dpg.configure_item("start", label="Start")
        dpg.bind_item_theme("start", self.th_start)
        dpg.configure_item("mode", enabled=True)
        dpg.set_value("state", "Ready")
        dpg.set_value("status", "")
        dpg.set_value("prompt", "")
        self._placeholder()
        self.view_size = (640, 480)
        dpg.set_value("tex_view", self.view_buf.ravel())
        self._set_status("IDLE")
        self._draw_neurons({})
        self._layout()
        self._show_mode_options()
        self.log("stopped")

    def log(self, line, severity=None):
        """One line in the event console: time, INFO / WARN / ERROR, message."""
        if not dpg.does_item_exist("log"):
            print(line)
            return
        if severity is None:
            low = line.lower()
            severity = ("ERROR" if any(w in low for w in ("error", "traceback", "exception", "failed")) else
                        "WARN" if any(w in low for w in ("warn", "not found", "refused", "did not", "cancel",
                                                          "no video", "stopped before")) else "INFO")
        with dpg.group(horizontal=True, parent="log") as row:
            dpg.add_text(time.strftime("%H:%M:%S"), color=DIM)
            self._pill(severity, severity, width=62, height=22)
            dpg.add_text(line, color=TEXT if severity == "INFO" else SEVERITY[severity], wrap=0)
        self.log_rows.append(row)
        if len(self.log_rows) > 300:
            dpg.delete_item(self.log_rows.pop(0))
        self.scroll_log = 2

    # ------------------------------------------------------------------------------------ every frame
    def _poll(self):
        if self.running_mode is None:
            return
        if self.conn is None:                               # worker still starting
            if self.proc is not None and self.proc.poll() is not None:
                self.log("the program stopped before it started:", "ERROR")
                self._finished(show_output=True)
            elif self.stop_asked and time.time() - self.stop_asked > 5:
                self._finished()
            return
        try:
            while self.conn.poll():
                msg = self.conn.recv()
                if msg[0] == "log":
                    if msg[1].strip():
                        self.log(msg[1])
                elif msg[0] == "event":
                    self.log(msg[2], msg[1])
                elif msg[0] == "frame":
                    self.frame, self.new_view = msg[1], True
                    self.frame_times = (self.frame_times + [time.time()])[-25:]
                    if self.status_kind == "STARTING":
                        self._set_status("LIVE")
                elif msg[0] == "screen":
                    self.screen, self.new_view = msg[1], True
                    if self.status_kind == "STARTING":
                        self._set_status("SETUP")
                elif msg[0] == "done":
                    self._finished()
                    return
        except (EOFError, OSError):
            self._finished()
            return
        if self.proc is not None and self.proc.poll() is not None and not self.conn.poll():
            self._finished()
        elif self.stop_asked and time.time() - self.stop_asked > 15:
            self.log("did not stop by itself: stopped", "WARN")
            self._finished()

    def _show_picture(self, img_bgr):
        h, w = img_bgr.shape[:2]
        w, h = min(w, TEX_W), min(h, TEX_H)
        self.view_buf[:h, :w, :3] = img_bgr[:h, :w, ::-1].astype(np.float32) / 255.0
        dpg.set_value("tex_view", self.view_buf.ravel())
        if (w, h) != self.view_size:
            self.view_size = (w, h)
            self._layout()

    def _text_w(self, s):
        try:
            return dpg.get_text_size(s, font=self.font_text)[0]
        except Exception:
            return 0.55 * TEXT_SIZE * len(s)

    def _chip(self, x, y, text, color=TEXT, right=False):
        """A small dark label over the camera picture."""
        w = self._text_w(text) + 16
        if right:
            x -= w
        dpg.draw_rectangle((x, y), (x + w, y + 24), color=(16, 20, 27, 170), fill=(16, 20, 27, 170), rounding=5,
                           parent="view_overlay")
        dpg.draw_text((x + 8, y + 4), text, color=color, size=TEXT_SIZE, parent="view_overlay")

    def _draw_overlay(self):
        """Frame around the picture, and over it: pictures per second and the flight read-out."""
        if not dpg.does_item_exist("view_overlay"):
            return
        dpg.delete_item("view_overlay", children_only=True)
        dw, dh = self.view_disp
        dpg.draw_rectangle((0, 0), (dw - 1, dh - 1), color=BORDER, thickness=1, parent="view_overlay")
        f = self.frame
        if self.running_mode in (None, "neo_setup", "neo_sticks") or f is None:
            return
        ts = self.frame_times
        fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0
        self._chip(10, 10, f"{fps:4.1f} FPS", DIM)
        fwd, right, up, yaw = f["cmd"]
        alt = f.get("height")
        tel = (f"ALT {alt:.1f} m   " if alt is not None else "") + f"SPD {fwd:+.2f} m/s   TURN {yaw:+.0f}°/s"
        self._chip(dw - 10, 10, tel, TEXT, right=True)
        if f.get("recording"):
            self._chip(10, dh - 34, "● REC", DANGER)

    def _draw_neurons(self, vals):
        """Neural activity, symmetric about the centre line: the left side of the brain grows to the left,
        the right side to the right. Senses (green) then commands (orange), firing rate in Hz."""
        dl = "neur_dl"
        self.last_vals = vals
        if not dpg.does_item_exist(dl):
            return
        dpg.delete_item(dl, children_only=True)
        W, gap = self.neur_w, 10
        cx = W / 2
        lt, rt = "firing rate in Hz, left", "right side of the brain"
        dpg.draw_text((cx - 8 - self._text_w(lt), 0), lt, color=DIM, size=TEXT_SIZE, parent=dl)
        dpg.draw_text((cx - self._text_w("|") / 2, 0), "|", color=DIM, size=TEXT_SIZE, parent=dl)
        dpg.draw_text((cx + 8, 0), rt, color=DIM, size=TEXT_SIZE, parent=dl)
        for side, x0, x1 in (("left", 0, cx - gap / 2), ("right", cx + gap / 2, W)):
            dpg.draw_rectangle((x0, 26), (x1, 48), color=FRAME, fill=FRAME, rounding=5, parent=dl)
            dpg.draw_text(((x0 + x1 - self._text_w(side)) / 2, 29), side, color=DIM, size=TEXT_SIZE, parent=dl)
        y = 56
        vw = self._text_w("000") + 8                           # room for the Hz value at each outer end
        for i, (lab, kl, kr, mx) in enumerate(ROWS):
            name, ident, is_in = _parse_row(lab)
            col = IN_COL if is_in else OUT_COL
            if i == 0 or i == self.n_in:
                if i == self.n_in:
                    dpg.draw_line((0, y + 2), (W, y + 2), color=BORDER, parent=dl)
                    y += 10
                dpg.draw_text((0, y), "SENSORY INPUT" if is_in else "MOTOR OUTPUT", color=col,
                              size=TEXT_SIZE, parent=dl)
                group = [r for r in ROWS if r[0].startswith("IN") == is_in]
                n = sum(1 for r in group if max(float(vals.get(r[1], 0)), float(vals.get(r[2], 0))) >= 0.5)
                note = f"{n} of {len(group)} active"
                dpg.draw_text((W - self._text_w(note), y), note, color=DIM, size=TEXT_SIZE, parent=dl)
                y += 24
            nw, iw = self._text_w(name), self._text_w(ident)       # name and cell type, centred
            x = cx - (nw + 10 + iw) / 2
            dpg.draw_text((x, y), name, color=TEXT, size=TEXT_SIZE, parent=dl)
            dpg.draw_text((x + nw + 10, y), ident, color=DIM, size=TEXT_SIZE, parent=dl)
            by = y + self.row_h - 15
            for k, left in ((kl, True), (kr, False)):
                v = float(vals.get(k, 0.0))
                txt = f"{v:.0f}" if v >= 0.5 else "-"
                frac = min(1.0, v / mx)
                if left:                                       # track from the value to the centre, fill from the centre
                    t0, t1 = vw, cx - gap / 2
                    f0, f1 = t1 - max(6, (t1 - t0) * frac), t1
                    tx = 0
                else:
                    t0, t1 = cx + gap / 2, W - vw
                    f0, f1 = t0, t0 + max(6, (t1 - t0) * frac)
                    tx = W - self._text_w(txt)
                dpg.draw_rectangle((t0, by), (t1, by + 7), color=FRAME, fill=FRAME, rounding=3, parent=dl)
                if frac > 0.004:
                    dpg.draw_rectangle((f0, by), (f1, by + 7), color=col, fill=col, rounding=3, parent=dl)
                dpg.draw_text((tx, by - 5), txt, color=col if v >= 0.5 else DIM, size=TEXT_SIZE, parent=dl)
            y += self.row_h

    def _update(self):
        if self.new_view:
            self.new_view = False
            if self.running_mode in ("neo_setup", "neo_sticks") and self.screen is not None:
                self._show_picture(self.screen["view"])
                dpg.set_value("prompt", "\n".join(self.screen["lines"]))
                dpg.set_value("state", "Setup" if self.running_mode == "neo_setup" else "Stick test")
            elif self.frame is not None:
                f = self.frame
                self._show_picture(f["view"])
                dpg.set_value("state", f["state"])
                dpg.set_value("status", ("   " + f["status"]) if f["status"] else "")
                self._draw_neurons({**f["inputs"], **f["rates"]})
                fwd, right, up, yaw = f["cmd"]
                hx, hy, d = f["home"]
                for tag, val in drone_values(f).items():
                    dpg.set_value(tag, val)
                self._home_arrow(hx, hy, d, f["psi"])
                if self.map is not None and f["levels"] is not None and len(f["levels"]) == len(self.map.level):
                    self.map.level[:] = f["levels"]
                    self.map_dirty = True
            self._draw_overlay()
        self._center_bottom()
        self._fit_left()
        if self.map is not None and self.map_dirty and time.time() - self.last_map > 0.03:
            self.map_dirty, self.last_map = False, time.time()
            self.map_buf[:] = self.map.rgba()
            dpg.set_value("tex_map", self.map_buf.ravel())
        if getattr(self, "scroll_log", 0):
            self.scroll_log -= 1
            dpg.set_y_scroll("log", dpg.get_y_scroll_max("log") + 100)

    def _home_arrow(self, hx, hy, d, psi):
        dpg.delete_item("home_arrow", children_only=True)
        cx, cy = 28, 28
        dpg.draw_circle((cx, cy), 24, color=BORDER, thickness=2, parent="home_arrow")
        if d > 0.3:
            ang = math.atan2(-hy, -hx) - psi
            dpg.draw_arrow((cx - 20 * math.sin(ang), cy - 20 * math.cos(ang)), (cx, cy), color=ACCENT, thickness=3,
                           size=6, parent="home_arrow")
        dpg.draw_text((cx - self._text_w("Home") / 2, cy + 28), "Home", color=DIM, size=TEXT_SIZE,
                      parent="home_arrow")

    def run(self):
        self.build()
        while dpg.is_dearpygui_running():
            self._poll()
            self._update()
            dpg.render_dearpygui_frame()
        self.close()

    def close(self):
        if self.running_mode is not None:
            self._stop()
            t0 = time.time()
            while self.proc is not None and self.proc.poll() is None and time.time() - t0 < 10:
                self._poll()
                time.sleep(0.05)
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
        if self.webots is not None and self.webots.poll() is None:
            self.webots.terminate()
        save_prefs(self.prefs)
        dpg.destroy_context()


def main():
    try:
        App().run()
    except Exception:                                       # started by double-click there is no terminal:
        import traceback                                    # keep the reason in a file and show it
        msg = traceback.format_exc()
        try:
            with open(ERROR_LOG, "w") as f:
                f.write(msg)
        except OSError:
            pass
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, f"FlyFly stopped with an error:\n\n{msg[-700:]}\n\nSaved in {ERROR_LOG}",
                                             "FlyFly", 0x10)
        raise


if __name__ == "__main__":
    main()
