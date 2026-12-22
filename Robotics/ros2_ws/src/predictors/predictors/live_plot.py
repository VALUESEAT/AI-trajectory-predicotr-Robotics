"""Live plot of the demo numbers (Jasim): NOW (head vs aircraft now) and AHEAD (AI prediction, 0.3 s).

Reads the CSV that demo_readout writes (~/demo_numbers.csv) and redraws every 0.5 s.
  python3 -m predictors.live_plot [path]
"""
import csv
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def read(path):
    t, now, ahead = [], [], []
    if not os.path.exists(path):
        return t, now, ahead
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                t.append(float(r["t"])); now.append(float(r["now_deg"]))
            except (ValueError, KeyError):
                continue
            try:
                ahead.append(float(r["ahead_deg"]))
            except (ValueError, KeyError):
                ahead.append(float("nan"))
    return t, now, ahead


def main(argv=None):
    argv = argv or sys.argv[1:]
    path = os.path.expanduser(argv[0] if argv else "~/demo_numbers.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.canvas.manager.set_window_title("AI pointing demo: live error")

    def draw(_):
        ax.clear()
        t, now, ahead = read(path)
        if t:
            ax.plot(t, now, color="tab:red", lw=1.5, label="NOW: head vs aircraft now")
            ax.plot(t, ahead, color="tab:green", lw=1.5, label="AHEAD: AI prediction (0.3 s) vs aircraft now")
            ax.text(0.01, 0.95, f"NOW {now[-1]:.3f} deg", transform=ax.transAxes, color="tab:red", va="top",
                    fontsize=13, weight="bold")
            if ahead and ahead[-1] == ahead[-1]:
                ax.text(0.01, 0.84, f"AHEAD {ahead[-1]:.3f} deg", transform=ax.transAxes, color="tab:green",
                        va="top", fontsize=13, weight="bold")
            ax.set_ylim(0, max(0.5, max(now[-300:]) * 1.1))
        ax.set_xlabel("time (s)")
        ax.set_ylabel("pointing error (deg)")
        ax.set_title("Pan-tilt head tracking an aircraft: error now vs error with the AI")
        ax.grid(alpha=0.3)
        if t:
            ax.legend(loc="upper right", fontsize=9)

    anim = FuncAnimation(fig, draw, interval=500, cache_frame_data=False)
    plt.tight_layout()
    plt.show()
    return anim


def run():
    main()


if __name__ == "__main__":
    main()
