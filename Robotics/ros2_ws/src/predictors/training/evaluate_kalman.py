"""Choose ACCEL_NOISE for the Kalman filter on training flights, then score it on test flights (Marwa). No ROS.

  python3 Robotics/flights/make_flights.py --batch        # once, makes the flights
  python3 Robotics/ros2_ws/src/predictors/training/evaluate_kalman.py \
      --train Robotics/flights/trajectories/train --test Robotics/flights/trajectories/test
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictors.aircraft_kalman import ACCEL_NOISE, AircraftKalman  # noqa: E402

DT = 0.1            # s between rows of a flight file
LEAD_STEPS = 3      # 3 rows = 0.3 s ahead
WARMUP = 20         # skip the first 2 s, while the filter learns the velocity
CANDIDATES = (1, 2, 5, 10, 20, 50, 100, 200)


def load_flights(folder):
    """True positions (x, y, z) of every flight in the folder."""
    files = sorted(Path(folder).glob("traj_*.csv"))
    if not files:
        raise SystemExit(f"no flights in {folder} (run: python3 Robotics/flights/make_flights.py --batch)")
    return [np.loadtxt(f, delimiter=",", skiprows=1)[:, 1:4] for f in files]


def angle_deg(a, b):
    """Angle between the directions to a and b, seen from the pan-tilt head."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))


def rms(errors):
    return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))


def evaluate(flights, accel_noise, sigma, seed):
    """RMS error 0.3 s ahead as (metres, degrees), for Kalman and for the raw measurement."""
    rng = np.random.default_rng(seed)
    errors = {"kalman": ([], []), "raw": ([], [])}
    for truth in flights:
        measured = truth + rng.normal(0.0, sigma, truth.shape)
        kf = AircraftKalman(sigma, accel_noise)
        predicted = []
        for i, z in enumerate(measured):
            kf.update(i * DT, z)
            predicted.append(kf.look_ahead(LEAD_STEPS * DT))
        future = truth[WARMUP + LEAD_STEPS:]             # where the aircraft really was 0.3 s later
        for name, guess in (("kalman", np.array(predicted)), ("raw", measured)):
            guess = guess[WARMUP:-LEAD_STEPS]
            errors[name][0].append(np.linalg.norm(guess - future, axis=1))
            errors[name][1].append(angle_deg(guess, future))
    return {name: (rms(m), rms(deg)) for name, (m, deg) in errors.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--sigma", type=float, default=10.0, help="measurement noise (m)")
    args = ap.parse_args()

    train = load_flights(args.train)[::5]                # every 5th flight is enough to choose one number
    test = load_flights(args.test)
    print(f"Choosing ACCEL_NOISE on {len(train)} training flights, noise {args.sigma} m")
    scores = {}
    for q in CANDIDATES:
        scores[q] = evaluate(train, q, args.sigma, seed=0)["kalman"]
        print(f"  {q:>4}: {scores[q][0]:6.2f} m  {scores[q][1]:.4f} deg")
    print(f"Best: {min(scores, key=lambda q: scores[q][0])} (the filter uses {ACCEL_NOISE:g})")

    print(f"Result on {len(test)} test flights, with ACCEL_NOISE = {ACCEL_NOISE:g}")
    for name, (m, deg) in evaluate(test, ACCEL_NOISE, args.sigma, seed=1).items():
        print(f"  {name:<6}: {m:6.2f} m  {deg:.4f} deg")


if __name__ == "__main__":
    main()
