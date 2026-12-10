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
BG = "black"
FG = "white"
TARGET = "#2ecc40"
SEAT = "#555555"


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
        self.no_signal = False
        self.test = False
        self.seats = [(0.0, 0.0)]
        self.drawn = None

    def project(self, xy, w, h):
        """World offset -> canvas pixel: the reader's facing direction is up."""
        fx, fy = math.cos(self.facing), math.sin(self.facing)
        rx, ry = fy, -fx  # the reader's right
        cx = sum(s[0] for s in self.seats) / len(self.seats)
        cy = sum(s[1] for s in self.seats) / len(self.seats)
        pts = [((s[0] - cx) * rx + (s[1] - cy) * ry, (s[0] - cx) * fx + (s[1] - cy) * fy) for s in self.seats]
        span = max(max(abs(p[0]) for p in pts), max(abs(p[1]) for p in pts), 1e-3)
        scale = 0.35 * min(w, h) / span
        x, y = xy[0] - cx, xy[1] - cy
        u, v = x * rx + y * ry, x * fx + y * fy
        return w / 2 + scale * u, h / 2 - scale * v

    def draw(self, now):
        blink_off = now < self.blink_until and int((self.blink_until - now) * 4) % 2 == 1
        key = (self.show, self.test, self.no_signal, tuple(self.seats), blink_off)
        if key == self.drawn:
            return False
        self.drawn = key
        c = self.canvas
        c.delete("all")
        w = max(c.winfo_width(), 100)
        h = max(c.winfo_height(), 100)
        r = 0.07 * min(w, h)
        if self.test:
            c.create_text(w / 2, 0.08 * h, text=f"screen read by {self.who}", fill=FG, font=("Helvetica", int(0.05 * h)))
            for i, s in enumerate(self.seats):
                x, y = self.project(s, w, h)
                c.create_oval(x - r, y - r, x + r, y + r, outline=FG, width=4)
                c.create_text(x, y, text=str(i + 1), fill=FG, font=("Helvetica", int(r)))
            c.create_text(w / 2, 0.94 * h, text="(you are here)", fill=SEAT, font=("Helvetica", int(0.03 * h)))
        elif self.show == UNKNOWN:
            c.create_text(w / 2, h / 2, text="?", fill=FG, font=("Helvetica", int(0.6 * h), "bold"))
        elif self.show >= 0:
            for i, s in enumerate(self.seats):
                x, y = self.project(s, w, h)
                if i == self.show:
                    if not blink_off:
                        c.create_oval(x - r, y - r, x + r, y + r, fill=TARGET, outline=TARGET)
                        c.create_text(x, y, text=str(i + 1), fill=BG, font=("Helvetica", int(r), "bold"))
                else:
                    c.create_oval(x - r, y - r, x + r, y + r, outline=SEAT, width=3)
        if self.no_signal:
            c.create_text(10, h - 10, anchor="sw", text="no signal", fill="#aa3333", font=("Helvetica", 14))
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
        seats = [tuple(s) for s in msg.get("seats") or [[0.0, 0.0]]]
        test = msg.get("state") == "test"
        changed = False
        for who, key in (("A", "for_a"), ("B", "for_b")):
            s = self.screens[who]
            show = int(msg.get(key, IDLE))
            if msg.get("state") == "idle":
                show = IDLE
            if s.show >= 0 and show >= 0 and show != s.show and msg.get("event") in ("switch", "heartbeat"):
                s.blink_until = now + BLINK_FOR
            changed = changed or show != s.show or test != s.test
            s.show, s.test, s.seats = show, test, seats
        return changed

    def demo_msg(self):
        seats = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]]
        steps = [
            ("idle", "stop", IDLE, IDLE, "", False),
            ("test", "test", IDLE, IDLE, "", False),
            ("episode", "start", 0, 0, "C0", False),
            ("episode", "start", 1, UNKNOWN, "G-A", False),
            ("episode", "start", UNKNOWN, 2, "G-B", False),
            ("episode", "start", UNKNOWN, 0, "S-B", False),
            ("episode", "switch", UNKNOWN, 1, "S-B", True),
            ("episode", "start", 0, 2, "X", False),
        ]
        state, event, a, b, cond, sw = steps[self.demo_step % len(steps)]
        self.demo_step += 1
        return {"type": "cue", "seq": self.demo_step, "wall_time": time.time(), "event": event, "state": state,
                "condition": cond, "for_a": a, "for_b": b, "switched": sw, "seats": seats}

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
