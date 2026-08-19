#!/usr/bin/env python3
"""Keyboard stand-in for the OpenArm Quest APK.

Speaks the collector's wire protocol (JSON over UDP :5006, see README
"Wire protocol") so the whole pipeline — UDP receiver, pose transform,
IK, Isaac, WebRTC video — can be exercised from a plain SSH terminal
before a headset is involved.

Run on the robot machine (raw-mode terminal, stdlib only):

    python3 kbm_quest_sender.py            # right hand
    python3 kbm_quest_sender.py --hand left

Keys (right hand default):
    w/s   forward/back   (-z/+z in Unity frame)
    a/d   left/right     (-x/+x)
    r/f   up/down        (+y/-y)
    g     toggle gripper (trigger 0 <-> 1)
    o     save episode  ("a" button)
    p     discard       ("b" button)
    h     move the OTHER hand instead
    q     quit
"""
import argparse
import json
import select
import socket
import sys
import termios
import time
import tty

STEP = 0.02          # metres per keypress
RATE_HZ = 30.0

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=5006)
parser.add_argument("--hand", choices=("right", "left"), default="right")
args = parser.parse_args()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Rest poses roughly where the Quest holds its controllers: chest
# height, half a metre ahead. Unity frame: x right, y up, z forward.
pos = {
    "right": {"x": 0.25, "y": 1.0, "z": 0.45},
    "left":  {"x": -0.25, "y": 1.0, "z": 0.45},
}
trig = {"right": 0.0, "left": 0.0}
active = args.hand
save_btn = False
discard_btn = False

IDENT_Q = {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}

def controller(side):
    return {**pos[side], **IDENT_Q}

def frame():
    return {
        "rc": controller("right"),
        "lc": controller("left"),
        "rf": {"x": 0.0, "y": 0.0, "z": 0.0, **IDENT_Q},
        "rt": trig["right"], "lt": trig["left"],
        "a": save_btn, "b": discard_btn,
        "vl": 0, "vr": 0,
    }

MOVES = {
    "w": ("z", -STEP), "s": ("z", +STEP),
    "a": ("x", -STEP), "d": ("x", +STEP),
    "r": ("y", +STEP), "f": ("y", -STEP),
}

fd = sys.stdin.fileno()
old = termios.tcgetattr(fd)
tty.setcbreak(fd)
print(f"streaming to {args.host}:{args.port} — active hand: {active} "
      f"(wasd/rf move, g grip, o save, p discard, h switch hand, q quit)",
      end="\r\n")
try:
    period = 1.0 / RATE_HZ
    while True:
        while select.select([sys.stdin], [], [], 0)[0]:
            k = sys.stdin.read(1).lower()
            if k == "q":
                raise KeyboardInterrupt
            if k == "h":
                active = "left" if active == "right" else "right"
                print(f"active hand: {active}          ", end="\r\n")
            elif k == "g":
                trig[active] = 0.0 if trig[active] > 0.5 else 1.0
                print(f"{active} trigger -> {trig[active]}", end="\r\n")
            elif k == "o":
                save_btn = True
                print("SAVE pressed", end="\r\n")
            elif k == "p":
                discard_btn = True
                print("DISCARD pressed", end="\r\n")
            elif k in MOVES:
                axis, d = MOVES[k]
                pos[active][axis] = round(pos[active][axis] + d, 4)
                p = pos[active]
                print(f"{active}: x={p['x']:+.2f} y={p['y']:+.2f} "
                      f"z={p['z']:+.2f}      ", end="\r\n")
        sock.sendto(json.dumps(frame()).encode(), (args.host, args.port))
        # Buttons are edge-ish: hold them for a few frames then clear.
        if save_btn or discard_btn:
            time.sleep(0.2)
            for _ in range(6):
                sock.sendto(json.dumps(frame()).encode(),
                            (args.host, args.port))
                time.sleep(period)
            save_btn = discard_btn = False
        time.sleep(period)
except KeyboardInterrupt:
    pass
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
    print("\nbye")
