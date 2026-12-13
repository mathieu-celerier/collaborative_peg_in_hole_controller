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
  - the test pattern: every seat numbered, and whose screen it is (check the orientation with
    the plate on a known seat before the session).
A small "no signal" appears in a corner when nothing has arrived for 2 s.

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

    def __init__(self, root, who, geometry, facing_deg, windowed):
        self.who = who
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
        pts = self.pegs()
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        rel = [((p[0] - cx) * rx + (p[1] - cy) * ry, (p[0] - cx) * fx + (p[1] - cy) * fy) for p in pts]
        span = max(max(abs(p[0]) for p in rel), max(abs(p[1]) for p in rel), 1e-3)
        scale = 0.30 * min(w, h) / span
        x, y = xy[0] - cx, xy[1] - cy
        u, v = x * rx + y * ry, x * fx + y * fy
        return w / 2 + scale * u, h / 2 - scale * v

    def anchors(self, c, w, h):
        """Who stands where, on every screen that shows a map: the reader at the bottom."""
        c.create_rectangle(0.30 * w, 0.975 * h, 0.70 * w, h, fill=FG, outline=FG)
        c.create_text(w / 2, 0.965 * h, anchor="s", text="you", fill=FG, font=(FONT, int(0.04 * h), "bold"))
        c.create_rectangle(0.30 * w, 0, 0.70 * w, 0.012 * h, fill=DIM, outline=DIM)
        c.create_text(w / 2, 0.022 * h, anchor="n", text="your partner", fill=DIM, font=(FONT, int(0.035 * h)))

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
        key = (self.show, self.test, self.no_signal, tuple(self.seats), self.hole_spacing, blink_off, trail)
        if key == self.drawn:
            return False
        self.drawn = key
        c = self.canvas
        c.delete("all")
        w = max(c.winfo_width(), 100)
        h = max(c.winfo_height(), 100)
        pairs = self.hole_spacing > 0.0
        r = (0.04 if pairs else 0.07) * min(w, h)
        if self.test:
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
            who: Screen(self.root, who, geom.get(who), facing.get(who, 0.0 if who == "A" else 180.0), args.windowed)
            for who in ("A", "B")
        }
        self.sock = None
        if not args.demo:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind((args.bind, args.port))
            self.sock.setblocking(False)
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
            s.show, s.test, s.seats = show, test, seats
            s.hole_spacing, s.hole_axis = spacing, axis
        return changed

    def demo_msg(self):
        # The 3 x 2 grid (rows along x, 50 mm pitch, reference row 2), turned seats included.
        seats = [[-0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.0],
                 [-0.025, -0.025, 90.0], [0.025, -0.025, 90.0], [-0.025, 0.025, 90.0], [0.025, 0.025, 90.0]]
        steps = [
            ("idle", "stop", IDLE, IDLE, "", False),
            ("test", "test", IDLE, IDLE, "", False),
            ("episode", "start", 0, 0, "C0", False),
            ("episode", "start", 2, UNKNOWN, "G-A", False),
            ("episode", "start", UNKNOWN, 4, "G-B", False),
            ("episode", "start", UNKNOWN, 0, "S-B", False),
            ("episode", "switch", UNKNOWN, 5, "S-B", True),
            ("episode", "start", 1, 6, "X", False),
        ]
        state, event, a, b, cond, sw = steps[self.demo_step % len(steps)]
        self.demo_step += 1
        return {"type": "cue", "seq": self.demo_step, "wall_time": time.time(), "event": event, "state": state,
                "condition": cond, "for_a": a, "for_b": b, "switched": sw, "seats": seats,
                "hole_spacing": 0.05, "hole_axis_deg": 90.0}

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
    ap.add_argument("--demo", action="store_true", help="no controller: cycle through the conditions every 3 s")
    Display(ap.parse_args()).run()


if __name__ == "__main__":
    main()
