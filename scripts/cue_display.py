#!/usr/bin/env python3
"""Draw the asymmetric cues on the participants' screens (controller side: src/CueProtocol.*).

Each person reads a screen standing behind their PARTNER: the screen "A" is the one person A
reads (it stands behind B). The controller decides everything and sends one JSON datagram per
change plus a heartbeat every 0.5 s; this program only draws the last state it received, and
logs every datagram with its own receive time, so what was on the glass can be put on the
session log's time line (`seq` is logged by both sides as collab_cue_seq / "seq").

What a screen shows:
  - between episodes: nothing (black);
  - a seat: the fixture's seats seen from above, from the reader's side, the target filled and
    numbered; a switch blinks the new target for a second;
  - "?": the reader is not told this time;
  - a keep-out zone (Z-A/Z-B, only on the screen of the one who is told): the target position
    filled red, "KEEP OUT"; solid red while the plate is in it, and a yellow "CLEAR" when it lifts;
  - the test pattern: every seat numbered, and whose screen it is (check the orientation with
    the plate on a known seat before the session).
When nothing has arrived for 2 s the screens go black with a small "no signal" in a corner.

Two monitors, full screen, no window decorations:

    python3 scripts/cue_display.py --screen A=1920x1080+1920+0 --screen B=1920x1080+3840+0 \\
        --facing A=0 --facing B=180 --log logs/real/<date>/cues.jsonl

`--facing` is the world direction (deg, in the x-y plane, from +x towards +y) the reader faces
when looking at their screen: that direction is drawn "up". On one monitor, for a dry run:

    python3 scripts/cue_display.py --windowed --demo

`--demo` cycles through the conditions without a controller.
"""

import argparse
import json
import math
import os
import socket
import sys
import time
import tkinter as tk

IDLE = -2
UNKNOWN = -1
NO_SIGNAL_AFTER = 2.0  # s
BLINK_FOR = 1.0  # s, after a switch
SWITCH_TRAIL_FOR = 3.0  # s, the old target and an arrow stay on after a switch
BG = "black"
FG = "white"
TARGET = "#2ecc40"
OLD_TARGET = "#1e5a26"
SEAT = "#9a9a9a"
DIM = "#777777"
FONT = "DejaVu Sans"
# --plate: the real fixture, two pegs on the table and the six-hole plate on top (peg_plate.STL, in
# the plate frame, whose origin is the controller's tool point). Seat i puts hole row PLATE_ROWS[i]
# on the pegs, so the seats are the plate shifted along its long axis; that axis is read off the
# seat offsets (seat 1 - seat 2). The plate is symmetric across its width, so which way its other
# axis points does not matter here.
PLATE_ROWS = (0.068, 0.153, 0.238)  # m, the hole rows along the plate
HALF_PAIR = 0.05  # m, the two holes of a row (and the two pegs) are 100 mm apart
PLATE_X = (0.0, 0.34)  # m, the plate body
PLATE_HALF_W = 0.09
HANDLE_X = (0.34, 0.388)
HANDLE_HALF_W = 0.045
HOLE_R = 0.010
PEG_R = 0.0085
CORNER_R = 0.018  # m, the plate's rounded corners as drawn
SWITCHED = "#ffe600"  # the target changed: arrow, frame, banner
GHOST = "#3c3c3c"  # the positions not asked for
# The plate is drawn neutral, like the real one: the cue is the pegs and the holes going on them.
PLATE_FILL = "#b9bdc2"
PLATE_EDGE = "#7d838a"
HANDLE_FILL = "#959ba2"
HOLE_FILL = "#1b1b1b"
PEG_FILL = "#f2f2f2"
HANDS_OFF = "#ffb000"
ZONE = "#ff2a2a"
# What the arm is doing by itself (the controller's "robot" field) -> the banner's second line.
ROBOT_MOVES = {"lifting": "the robot is lifting the plate", "homing": "the robot is going home",
               "moving": "the robot is moving the plate to the start"}


def parse_pairs(items, cast, name):
    out = {}
    for item in items or []:
        if "=" not in item:
            sys.exit(f"--{name} expects WHO=VALUE, got {item!r}")
        who, value = item.split("=", 1)
        who = who.strip().upper()
        if who not in ("A", "B"):
            sys.exit(f"--{name}: WHO is A or B, got {who!r}")
        out[who] = cast(value)
    return out


class Screen:
    """One participant's screen: a borderless window and what it currently shows."""

    def __init__(self, root, who, geometry, facing_deg, windowed, plate=False):
        self.who = who
        self.plate_mode = plate
        self.win = tk.Toplevel(root)
        self.win.title(f"cue screen read by {who}")
        self.win.configure(bg=BG)
        if windowed:
            self.win.geometry(geometry or "640x400")
        else:
            self.win.overrideredirect(True)
            if geometry:
                self.win.geometry(geometry)
            else:
                self.win.attributes("-fullscreen", True)
        self.canvas = tk.Canvas(self.win, bg=BG, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.facing = math.radians(facing_deg)
        self.show = IDLE
        self.blink_until = 0.0
        self.prev_show = IDLE  # the target before the last switch
        self.trail_until = 0.0
        self.no_signal = False
        self.test = False
        self.seats = [(0.0, 0.0, 0.0)]
        self.hole_spacing = 0.0  # 0: draw each seat as a circle; > 0: as the pair of pegs it sits on
        self.hole_axis = 0.0  # rad, world direction from one hole to the other at heading 0
        self.robot = ""  # the arm moving by itself: a "hands off" banner over everything
        # Keep-out zone, when this reader is the one told about it.
        self.zone = False
        self.zone_inside = False
        self.zone_radius = 0.0
        self.zone_approach = (1.0, 0.0)  # unit, world: from the target towards where the plate started
        self.clear_until = 0.0
        self.trial = 0  # 1-based, and the session's count: shown in a corner during a trial
        self.n_trials = 0
        self.drawn = None

    def seat_pegs(self, seat):
        """The two pegs a seat sits on (world offsets), or [centre] without hole geometry."""
        x, y = seat[0], seat[1]
        if self.hole_spacing <= 0.0:
            return [(x, y)]
        a = self.hole_axis + math.radians(seat[2] if len(seat) > 2 else 0.0)
        dx, dy = 0.5 * self.hole_spacing * math.cos(a), 0.5 * self.hole_spacing * math.sin(a)
        return [(x - dx, y - dy), (x + dx, y + dy)]

    def pegs(self):
        """Every peg, once: the seats share them on the grid."""
        out = []
        for seat in self.seats:
            for p in self.seat_pegs(seat):
                if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 1e-3 for q in out):
                    out.append(p)
        return out

    def project(self, xy, w, h):
        """World offset -> canvas pixel: the reader's facing direction is up."""
        fx, fy = math.cos(self.facing), math.sin(self.facing)
        rx, ry = fy, -fx  # the reader's right
        pts = self.extent() if self.plate_mode else self.pegs()
        cx = 0.5 * (min(p[0] for p in pts) + max(p[0] for p in pts))
        cy = 0.5 * (min(p[1] for p in pts) + max(p[1] for p in pts))
        rel = [((p[0] - cx) * rx + (p[1] - cy) * ry, (p[0] - cx) * fx + (p[1] - cy) * fy) for p in pts]
        if self.plate_mode:
            half_u = max(max(abs(p[0]) for p in rel), 1e-3)
            half_v = max(max(abs(p[1]) for p in rel), 1e-3)
            scale = min(0.44 * w / half_u, 0.30 * h / half_v)
        else:
            span = max(max(abs(p[0]) for p in rel), max(abs(p[1]) for p in rel), 1e-3)
            scale = 0.30 * min(w, h) / span
        x, y = xy[0] - cx, xy[1] - cy
        u, v = x * rx + y * ry, x * fx + y * fy
        return w / 2 + scale * u, h / 2 - scale * v

    # --- the plate on two pegs (--plate) ---
    def plate_axes(self):
        """(u, v): the plate's long axis in the world, and the one across it."""
        if len(self.seats) >= 2:
            dx, dy = self.seats[0][0] - self.seats[1][0], self.seats[0][1] - self.seats[1][1]
            n = math.hypot(dx, dy)
            if n > 1e-6:
                return (dx / n, dy / n), (-dy / n, dx / n)
        return (1.0, 0.0), (0.0, 1.0)

    def plate_point(self, seat, px, py):
        (ux, uy), (vx, vy) = self.plate_axes()
        return seat[0] + px * ux + py * vx, seat[1] + px * uy + py * vy

    def plate_pegs(self):
        return [self.plate_point(self.seats[0], PLATE_ROWS[0], s * HALF_PAIR) for s in (-1, 1)]

    def rounded(self, seat, x0, x1, half, r, open_side=None):
        """A rounded rectangle in the plate frame, as world points (open_side: no rounding at x0)."""
        pts = []
        corners = ((x1 - r, -half + r, -90, 0), (x1 - r, half - r, 0, 90), (x0 + r, half - r, 90, 180),
                   (x0 + r, -half + r, 180, 270))
        for cx, cy, a0, a1 in corners:
            if open_side == "x0" and cx < 0.5 * (x0 + x1):
                pts += [(x0, cy + (r if a0 == 90 else -r))]
                continue
            for k in range(7):
                a = math.radians(a0 + (a1 - a0) * k / 6)
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return [self.plate_point(seat, x, y) for x, y in pts]

    def plate_outline(self, seat):
        body = [self.plate_point(seat, x, y) for x, y in ((PLATE_X[0], -PLATE_HALF_W), (PLATE_X[1], -PLATE_HALF_W),
                                                          (PLATE_X[1], PLATE_HALF_W), (PLATE_X[0], PLATE_HALF_W))]
        handle = [self.plate_point(seat, x, y) for x, y in ((HANDLE_X[0], -HANDLE_HALF_W), (HANDLE_X[1], -HANDLE_HALF_W),
                                                            (HANDLE_X[1], HANDLE_HALF_W), (HANDLE_X[0], HANDLE_HALF_W))]
        return body, handle

    def extent(self):
        pts = list(self.plate_pegs())
        for seat in self.seats:
            body, handle = self.plate_outline(seat)
            pts += body + handle
        return pts

    def radius(self, metres, w, h):
        (x0, y0) = self.project(self.seats[0][:2], w, h)
        (x1, y1) = self.project(self.plate_point(self.seats[0], metres, 0.0), w, h)
        return math.hypot(x1 - x0, y1 - y0)

    def draw_plate(self, c, seat, w, h, fill, outline, labels=False, dash=None):
        """The plate seen from above on `seat`: body, handle, its six holes. Returns its centre."""
        flat = lambda pts: [v for p in pts for v in self.project(p, w, h)]
        width = max(2, int(0.005 * min(w, h)))
        body = self.rounded(seat, PLATE_X[0], PLATE_X[1], PLATE_HALF_W, CORNER_R)
        handle = self.rounded(seat, HANDLE_X[0] - CORNER_R, HANDLE_X[1], HANDLE_HALF_W, 0.012)
        kw = {"dash": dash} if dash else {}
        c.create_polygon(flat(handle), fill=(HANDLE_FILL if fill else ""), outline=outline, width=width, **kw)
        c.create_polygon(flat(body), fill=fill or "", outline=outline, width=width, **kw)
        hr = self.radius(HOLE_R, w, h)
        for i, row in enumerate(PLATE_ROWS):
            for side in (-1, 1):
                x, y = self.project(self.plate_point(seat, row, side * HALF_PAIR), w, h)
                c.create_oval(x - hr, y - hr, x + hr, y + hr, fill=HOLE_FILL if fill else "", outline=outline,
                              width=max(1, width // 2), **kw)
            if labels:
                x, y = self.project(self.plate_point(seat, row, 0.0), w, h)
                c.create_text(x, y, text=str(i + 1), fill=FG, font=(FONT, int(2.6 * hr), "bold"))
        return self.project(self.plate_point(seat, 0.5 * (PLATE_X[0] + PLATE_X[1]), 0.0), w, h)

    def draw_ghosts(self, c, w, h, skip=()):
        """Every position the plate can take, faint, so the target reads as one of them."""
        flat = lambda pts: [v for p in pts for v in self.project(p, w, h)]
        for i, seat in enumerate(self.seats):
            if i not in skip:
                body = self.rounded(seat, PLATE_X[0], PLATE_X[1], PLATE_HALF_W, CORNER_R)
                c.create_polygon(flat(body), fill="", outline=GHOST, width=2, dash=(6, 6))

    def draw_pegs(self, c, w, h, color=TARGET):
        """The two pegs, fixed to the table: bright pins, and a faint line through them that stays
        visible beside the plate, so where the plate sits against them reads at a glance."""
        pr = self.radius(HOLE_R, w, h)
        (p0, p1) = [self.project(p, w, h) for p in self.plate_pegs()]
        # Marks on the table just outside the plate, in line with the pegs.
        seat0 = self.seats[0]
        for side in (-1, 1):
            a = self.project(self.plate_point(seat0, PLATE_ROWS[0], side * (PLATE_HALF_W + 0.012)), w, h)
            b = self.project(self.plate_point(seat0, PLATE_ROWS[0], side * (PLATE_HALF_W + 0.045)), w, h)
            c.create_line(a[0], a[1], b[0], b[1], fill=color, width=max(3, int(0.008 * min(w, h))),
                          capstyle=tk.ROUND)
        for x, y in (p0, p1):
            c.create_oval(x - pr, y - pr, x + pr, y + pr, fill=color, outline=color)

    def zone_limit(self):
        """The plate zone_radius short of the target, back along the line of seats towards where it
        came from, and the end of it that leads towards the target (plate x)."""
        seat = self.seats[self.show]
        (ux, uy), _ = self.plate_axes()
        back = 1.0 if self.zone_approach[0] * ux + self.zone_approach[1] * uy >= 0.0 else -1.0
        limit = (seat[0] + back * self.zone_radius * ux, seat[1] + back * self.zone_radius * uy) + tuple(seat[2:])
        return limit, (PLATE_X[0] if back > 0.0 else HANDLE_X[1])

    def draw_zone_map(self, c, w, h):
        """Keep-out zone on the plate (Mathieu, 12-17: "show until where it's ok to go"): the plate
        drawn grey where it may go now, as if that were the target; the real target behind it as a
        red dashed outline, "blocked"; a thick red stop line at the front of the grey plate. Solid red
        target while the plate is in the zone. When the zone lifts the grey plate goes to the target."""
        flat = lambda pts: [v for p in pts for v in self.project(p, w, h)]
        width = max(3, int(0.008 * min(w, h)))
        seat = self.seats[self.show]
        limit, front = self.zone_limit()
        self.draw_ghosts(c, w, h, skip=(self.show,))
        body = self.rounded(seat, PLATE_X[0], PLATE_X[1], PLATE_HALF_W, CORNER_R)
        handle = self.rounded(seat, HANDLE_X[0] - CORNER_R, HANDLE_X[1], HANDLE_HALF_W, 0.012)
        for poly in (handle, body):
            if self.zone_inside:
                c.create_polygon(flat(poly), fill=ZONE, outline=ZONE, width=width)
            else:
                c.create_polygon(flat(poly), fill="", outline=ZONE, width=width, dash=(14, 8))
        self.draw_plate(c, limit, w, h, PLATE_FILL, PLATE_EDGE)
        self.draw_pegs(c, w, h)
        half = PLATE_HALF_W + 0.015
        a0 = self.project(self.plate_point(limit, front, -half), w, h)
        a1 = self.project(self.plate_point(limit, front, half), w, h)
        c.create_line(a0[0], a0[1], a1[0], a1[1], fill=ZONE, width=3 * width, capstyle=tk.ROUND)
        # "STOP" beside the line, on whichever side of the screen has room (below the plate).
        lo = a0 if a0[1] > a1[1] else a1
        c.create_text(lo[0], lo[1] + 0.015 * h, anchor="n", text="STOP", fill=ZONE, font=(FONT, int(0.055 * h), "bold"))

    def draw_zone(self, c, w, h):
        """The keep-out banner, and without --plate a ring of the zone's radius round the target."""
        seat = self.seats[self.show]
        width = max(3, int(0.008 * min(w, h)))
        if not self.plate_mode:
            fill = dict(fill=ZONE) if self.zone_inside else dict(fill=ZONE, stipple="gray25")
            x0, y0 = self.project(seat[:2], w, h)
            x1, y1 = self.project((seat[0] + self.zone_radius * self.zone_approach[0],
                                   seat[1] + self.zone_radius * self.zone_approach[1]), w, h)
            r = math.hypot(x1 - x0, y1 - y0)
            c.create_oval(x0 - r, y0 - r, x0 + r, y0 + r, outline=ZONE, width=width, **fill)
        c.create_text(0.05 * w, 0.07 * h, anchor="nw", text="TOO FAR - BACK OFF" if self.zone_inside else "TARGET BLOCKED - STOP AT THE LINE",
                      fill=ZONE, font=(FONT, int(0.06 * h), "bold"))

    def draw_clear(self, c, w, h, blink_off):
        """The zone lifted: a yellow frame and "CLEAR", flashing, then held for a moment."""
        b = int(0.025 * min(w, h))
        c.create_rectangle(b / 2, b / 2, w - b / 2, h - b / 2, outline=SWITCHED, width=b)
        if not blink_off:
            c.create_text(0.05 * w, 0.07 * h, anchor="nw", text="CLEAR - GO IN", fill=SWITCHED,
                          font=(FONT, int(0.08 * h), "bold"))

    def draw_plate_map(self, c, w, h, blink_off, trail):
        self.draw_ghosts(c, w, h, skip=(self.show,))
        old = self.draw_plate(c, self.seats[self.prev_show], w, h, None, FG, dash=(10, 6)) if trail else None
        new = None
        if self.show < len(self.seats) and not blink_off:
            new = self.draw_plate(c, self.seats[self.show], w, h, PLATE_FILL, PLATE_EDGE)
        self.draw_pegs(c, w, h)
        if trail:
            self.switch_arrow(c, w, h, old, self.project(self.plate_point(
                self.seats[self.show], 0.5 * (PLATE_X[0] + PLATE_X[1]), 0.0), w, h), blink_off)

    def switch_arrow(self, c, w, h, old, new, blink_off):
        """The target changed: a frame round the screen, a banner, and a big arrow beside the plate
        pointing the way it moved. All of it flashes with the new plate, then holds until the trail ends."""
        dx, dy = new[0] - old[0], new[1] - old[1]
        d = math.hypot(dx, dy)
        color = BG if blink_off else SWITCHED
        b = int(0.025 * min(w, h))
        c.create_rectangle(b / 2, b / 2, w - b / 2, h - b / 2, outline=SWITCHED, width=b)
        c.create_text(0.05 * w, 0.07 * h, anchor="nw", text="CHANGED", fill=SWITCHED, font=(FONT, int(0.08 * h), "bold"))
        if d < 1.0:
            return
        ux, uy = dx / d, dy / d
        half = max(0.5 * d, 0.2 * w if abs(ux) >= abs(uy) else 0.2 * h)
        if abs(ux) >= abs(uy):  # sideways on this screen: the arrow runs below the plate
            mx, my = 0.5 * (old[0] + new[0]), 0.87 * h
            mx = min(max(mx, half + 0.04 * w), w - half - 0.04 * w)
        else:  # towards or away from the reader: the arrow runs beside the plate
            mx, my = 0.9 * w, 0.5 * (old[1] + new[1])
            my = min(max(my, half + 0.1 * h), h - half - 0.1 * h)
        x0, y0, x1, y1 = mx - ux * half, my - uy * half, mx + ux * half, my + uy * half
        t = 0.035 * min(w, h)
        shape = (3.2 * t, 3.2 * t, 1.6 * t)
        c.create_line(x0, y0, x1, y1, fill=BG, width=int(t + 8), arrow=tk.LAST,
                      arrowshape=(shape[0] + 6, shape[1] + 6, shape[2] + 4))
        c.create_line(x0, y0, x1, y1, fill=color, width=int(t), arrow=tk.LAST, arrowshape=shape)

    def anchors(self, c, w, h):
        """Who stands where, on every screen that shows a map: the reader at the bottom."""
        c.create_rectangle(0.30 * w, 0.975 * h, 0.70 * w, h, fill=FG, outline=FG)
        c.create_text(w / 2, 0.965 * h, anchor="s", text="you", fill=FG, font=(FONT, int(0.04 * h), "bold"))
        c.create_rectangle(0.30 * w, 0, 0.70 * w, 0.012 * h, fill=DIM, outline=DIM)
        c.create_text(w / 2, 0.022 * h, anchor="n", text="your partner", fill=DIM, font=(FONT, int(0.035 * h)))

    def hands_off(self, c, w, h):
        """The arm is moving by itself: a full-screen warning between trials, a frame during one."""
        line = ROBOT_MOVES.get(self.robot, "the robot is moving")
        b = int(0.03 * min(w, h))
        c.create_rectangle(b / 2, b / 2, w - b / 2, h - b / 2, outline=HANDS_OFF, width=b)
        if self.show >= 0 or self.show == UNKNOWN:
            c.create_text(w / 2, 0.08 * h, text="hands off: " + line, fill=HANDS_OFF, font=(FONT, int(0.045 * h), "bold"))
            return
        c.delete("all")
        c.create_rectangle(b / 2, b / 2, w - b / 2, h - b / 2, outline=HANDS_OFF, width=b)
        c.create_text(w / 2, 0.42 * h, text="HANDS OFF", fill=HANDS_OFF, font=(FONT, int(0.18 * h), "bold"))
        c.create_text(w / 2, 0.66 * h, text=line, fill=FG, font=(FONT, int(0.06 * h)))

    def plate(self, c, seat, w, h, r, color):
        """The plate on a seat, seen from above: a bar over its two pegs, holes drawn on them."""
        (x0, y0), (x1, y1) = [self.project(p, w, h) for p in self.seat_pegs(seat)]
        c.create_line(x0, y0, x1, y1, fill=color, width=int(3.4 * r), capstyle=tk.ROUND)
        for x, y in ((x0, y0), (x1, y1)):
            c.create_oval(x - 0.8 * r, y - 0.8 * r, x + 0.8 * r, y + 0.8 * r, fill=BG, outline=BG)
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def draw(self, now):
        blink_off = now < self.blink_until and int((self.blink_until - now) * 4) % 2 == 1
        trail = now < self.trail_until and 0 <= self.prev_show < len(self.seats)
        clear = now < self.clear_until
        clear_off = clear and int((self.clear_until - now) * 4) % 2 == 1 and self.clear_until - now > SWITCH_TRAIL_FOR - BLINK_FOR
        key = (self.show, self.test, self.no_signal, tuple(self.seats), self.hole_spacing, blink_off, trail, self.robot,
               self.zone, self.zone_inside, clear, clear_off, self.trial, self.n_trials)
        if key == self.drawn:
            return False
        self.drawn = key
        c = self.canvas
        c.delete("all")
        w = max(c.winfo_width(), 100)
        h = max(c.winfo_height(), 100)
        pairs = self.hole_spacing > 0.0
        r = (0.04 if pairs else 0.07) * min(w, h)
        if self.test and self.plate_mode:
            c.create_text(0.03 * w, 0.05 * h, anchor="nw", text=f"screen read by {self.who}", fill=FG,
                          font=(FONT, int(0.045 * h)))
            self.draw_ghosts(c, w, h, skip=(0,))
            self.draw_plate(c, self.seats[0], w, h, None, FG, labels=True)
            self.draw_pegs(c, w, h)
            self.anchors(c, w, h)
        elif self.test:
            c.create_text(0.03 * w, 0.05 * h, anchor="nw", text=f"screen read by {self.who}", fill=FG,
                          font=(FONT, int(0.045 * h)))
            if pairs:
                for p in self.pegs():
                    x, y = self.project(p, w, h)
                    c.create_oval(x - r, y - r, x + r, y + r, outline=SEAT, width=4)
            for i, s in enumerate(self.seats):
                x, y = self.project(s, w, h)
                if not pairs:
                    c.create_oval(x - r, y - r, x + r, y + r, outline=FG, width=4)
                c.create_text(x, y, text=str(i + 1), fill=FG, font=(FONT, int(r if not pairs else 1.2 * r), "bold"))
            self.anchors(c, w, h)
        elif self.show == UNKNOWN:
            c.create_text(w / 2, h / 2, text="?", fill=FG, font=(FONT, int(0.5 * h), "bold"))
            self.anchors(c, w, h)
        elif self.show >= 0 and self.plate_mode and self.zone and self.show < len(self.seats):
            self.draw_zone_map(c, w, h)
            self.anchors(c, w, h)
        elif self.show >= 0 and self.plate_mode:
            self.draw_plate_map(c, w, h, blink_off, trail)
            self.anchors(c, w, h)
        elif self.show >= 0 and pairs:
            for p in self.pegs():
                x, y = self.project(p, w, h)
                c.create_oval(x - r, y - r, x + r, y + r, outline=SEAT, width=4)
            old = self.plate(c, self.seats[self.prev_show], w, h, r, OLD_TARGET) if trail else None
            if self.show < len(self.seats):
                new = self.plate(c, self.seats[self.show], w, h, r, BG if blink_off else TARGET)
                if old is not None and math.hypot(new[0] - old[0], new[1] - old[1]) > 1.0:
                    d = math.hypot(new[0] - old[0], new[1] - old[1])
                    ux, uy = (new[0] - old[0]) / d, (new[1] - old[1]) / d
                    c.create_line(old[0] + 0.1 * d * ux, old[1] + 0.1 * d * uy, new[0], new[1],
                                  fill=FG, width=int(0.35 * r), arrow=tk.LAST,
                                  arrowshape=(1.2 * r, 1.4 * r, 0.6 * r))
            if trail:
                c.create_text(0.15 * w, h / 2, text="changed", fill=FG, font=(FONT, int(0.06 * h), "bold"))
            self.anchors(c, w, h)
        elif self.show >= 0:
            for i, s in enumerate(self.seats):
                x, y = self.project(s, w, h)
                if i == self.show:
                    if not blink_off:
                        c.create_oval(x - r, y - r, x + r, y + r, fill=TARGET, outline=TARGET)
                        c.create_text(x, y, text=str(i + 1), fill=BG, font=(FONT, int(r), "bold"))
                else:
                    c.create_oval(x - r, y - r, x + r, y + r, outline=SEAT, width=4)
            self.anchors(c, w, h)
        if self.show >= 0 and self.show < len(self.seats) and not self.test:
            if self.zone:
                self.draw_zone(c, w, h)
            elif clear:
                self.draw_clear(c, w, h, clear_off)
        if (self.show >= 0 or self.show == UNKNOWN) and not self.test and self.trial > 0:
            c.create_text(0.97 * w, 0.03 * h, anchor="ne", text=f"trial {self.trial}", fill=DIM,
                          font=(FONT, int(0.045 * h), "bold"))
        if self.robot:
            self.hands_off(c, w, h)
        if self.no_signal:
            c.create_text(0.97 * w, 0.97 * h, anchor="se", text="no signal", fill="#cc3333", font=(FONT, int(0.03 * h)))
        return True


class Display:
    def __init__(self, args):
        self.args = args
        self.root = tk.Tk()
        self.root.withdraw()
        geom = parse_pairs(args.screen, str, "screen")
        facing = parse_pairs(args.facing, float, "facing")
        self.screens = {
            who: Screen(self.root, who, geom.get(who), facing.get(who, 0.0 if who == "A" else 180.0), args.windowed,
                        getattr(args, "plate", False))
            for who in ("A", "B")
        }
        self.sock = None
        if not args.demo:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind((args.bind, args.port))
            self.sock.setblocking(False)
        if args.log:  # the day's log folder may not exist yet: the controller makes it at its own start
            os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
        self.log = open(args.log, "a", buffering=1) if args.log else None
        self.last_rx = 0.0
        self.last_seq = None
        self.demo_step = 0
        self.demo_next = 0.0
        for s in self.screens.values():
            s.win.bind("<Escape>", lambda e: self.quit())
        print(f"cue_display: {'demo' if args.demo else f'listening on {args.bind}:{args.port}'}; Esc quits", flush=True)

    def quit(self):
        if self.log:
            self.log.close()
        self.root.destroy()

    def apply(self, msg, now):
        """Take one controller state. Returns True when a screen changed what it shows."""
        seats = [tuple(s) for s in msg.get("seats") or [[0.0, 0.0, 0.0]]]
        spacing = float(msg.get("hole_spacing", 0.0) or 0.0)
        axis = math.radians(float(msg.get("hole_axis_deg", 0.0) or 0.0))
        test = msg.get("state") == "test"
        changed = False
        for who, key in (("A", "for_a"), ("B", "for_b")):
            s = self.screens[who]
            show = int(msg.get(key, IDLE))
            if msg.get("state") == "idle":
                show = IDLE
            if s.show >= 0 and show >= 0 and show != s.show and msg.get("event") in ("switch", "heartbeat"):
                s.blink_until = now + BLINK_FOR
                s.prev_show, s.trail_until = s.show, now + SWITCH_TRAIL_FOR
            elif show != s.show:
                s.trail_until = 0.0
            changed = changed or show != s.show or test != s.test
            robot = str(msg.get("robot", "") or "")
            changed = changed or robot != s.robot
            s.show, s.test, s.seats, s.robot = show, test, seats, robot
            s.trial, s.n_trials = int(msg.get("trial", 0) or 0), int(msg.get("n_trials", 0) or 0)
            mine = msg.get("zone_for") == who and show >= 0
            zone = mine and bool(msg.get("zone_active"))
            inside = zone and bool(msg.get("zone_inside"))
            if mine and msg.get("event") == "zone_off":
                s.clear_until = now + SWITCH_TRAIL_FOR
            elif not mine:
                s.clear_until = 0.0
            changed = changed or zone != s.zone or inside != s.zone_inside
            s.zone, s.zone_inside = zone, inside
            s.zone_radius = float(msg.get("zone_radius", 0.0) or 0.0)
            appr = msg.get("zone_approach") or [1.0, 0.0]
            s.zone_approach = (float(appr[0]), float(appr[1]))
            s.hole_spacing, s.hole_axis = spacing, axis
        return changed

    def demo_msg(self):
        # The 3 x 2 grid (rows side by side along y, 50 mm pitch, reference row 2), turned seats included.
        seats = [[0.0, -0.05, 0.0], [0.0, 0.0, 0.0], [0.0, 0.05, 0.0],
                 [0.025, -0.025, 90.0], [0.025, 0.025, 90.0], [-0.025, -0.025, 90.0], [-0.025, 0.025, 90.0]]
        steps = [
            ("idle", "stop", IDLE, IDLE, "", False),
            ("test", "test", IDLE, IDLE, "", False),
            ("episode", "start", 0, 0, "C0", False),
            ("episode", "start", 2, UNKNOWN, "G-A", False),
            ("episode", "start", UNKNOWN, 4, "G-B", False),
            ("episode", "start", UNKNOWN, 0, "S-B", False),
            ("episode", "switch", UNKNOWN, 5, "S-B", True),
            ("episode", "start", 1, 6, "X", False),
            ("episode", "start", 0, 0, "Z-A", False),
            ("episode", "zone_in", 0, 0, "Z-A", False),
            ("episode", "zone_off", 0, 0, "Z-A", False),
        ]
        state, event, a, b, cond, sw = steps[self.demo_step % len(steps)]
        self.demo_step += 1
        msg = {"type": "cue", "seq": self.demo_step, "wall_time": time.time(), "event": event, "state": state,
               "condition": cond, "for_a": a, "for_b": b, "switched": sw, "seats": seats,
               "hole_spacing": 0.05, "hole_axis_deg": 180.0}
        if self.args.plate:  # the real fixture: three seats along x, 85 mm apart
            msg.update(seats=[[0.0, 0.0, 0.0], [-0.085, 0.0, 0.0], [-0.17, 0.0, 0.0]], hole_spacing=0.0)
            msg.update(for_a=min(a, 2), for_b=min(b, 2))
        if cond.startswith("Z-"):
            msg.update(zone_for=cond[2], zone_active=event != "zone_off", zone_inside=event == "zone_in",
                       zone_radius=0.05, zone_approach=[-1.0, 0.0])
        return msg

    def poll(self):
        now = time.time()
        msgs = []
        if self.sock is not None:
            while True:
                try:
                    data, _ = self.sock.recvfrom(65536)
                except BlockingIOError:
                    break
                try:
                    msgs.append(json.loads(data.decode()))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    print("cue_display: dropped a malformed datagram", file=sys.stderr)
        elif now >= self.demo_next:
            msgs.append(self.demo_msg())
            self.demo_next = now + 3.0
        for msg in msgs:
            self.last_rx = now
            changed = self.apply(msg, now)
            if self.log and (changed or msg.get("event") != "heartbeat"):
                self.log.write(json.dumps({"rx_time": now, "changed": changed, **msg}) + "\n")
            self.last_seq = msg.get("seq")
        no_signal = not self.args.demo and now - self.last_rx > NO_SIGNAL_AFTER
        drawn = False
        for s in self.screens.values():
            s.no_signal = no_signal
            if no_signal:  # the controller is gone: never leave a stale target on the glass
                s.show, s.test, s.robot, s.zone, s.zone_inside = IDLE, False, "", False, False
                s.trail_until = s.clear_until = 0.0
            drawn = s.draw(now) or drawn
        if drawn:
            self.root.update_idletasks()
            if self.log and msgs:
                self.log.write(json.dumps({"drawn_time": time.time(), "seq": self.last_seq}) + "\n")
        self.root.after(5, self.poll)

    def run(self):
        self.root.after(50, self.poll)
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5700, help="collection.cues.port (default 5700)")
    ap.add_argument("--bind", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    ap.add_argument("--screen", action="append", metavar="WHO=GEOMETRY",
                    help="window geometry of the screen WHO reads, e.g. A=1920x1080+1920+0 (default: full screen)")
    ap.add_argument("--facing", action="append", metavar="WHO=DEG",
                    help="world direction WHO faces when reading, drawn up (default A=0, B=180)")
    ap.add_argument("--log", help="append every datagram and redraw, with receive times, to this JSONL file")
    ap.add_argument("--windowed", action="store_true", help="ordinary windows (dry run on one monitor)")
    ap.add_argument("--plate", action="store_true",
                    help="draw the real fixture: two pegs, and the six-hole plate on the target (seats = hole rows)")
    ap.add_argument("--demo", action="store_true", help="no controller: cycle through the conditions every 3 s")
    ap.add_argument("--bg", default="black",
                    help="background colour, e.g. '#505050': a glossy panel showing black reflects the other "
                         "screen; a lit grey drowns the reflection (default black)")
    args = ap.parse_args()
    global BG
    BG = args.bg
    Display(args).run()


if __name__ == "__main__":
    main()
