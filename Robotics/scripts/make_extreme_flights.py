"""Extreme, hard-to-predict flights for stress-testing the predictors (Jasim).

Rafay's generator (Robotics/flights/make_flights.py) makes airliner-like flights: turns of at most 3 deg/s. This one
makes fighter-like flights that change what they do every 1 to 4 seconds:
  turn rate     up to +-20 deg/s (about 8 g at 230 m/s), reversed at random, rolled in within about 1 s
  climb / dive  flight-path angle up to +-30 deg, changed at up to 12 deg/s
  speed         120 to 280 m/s, changed at up to 25 m/s^2
The aircraft is steered back when it nears the edges of the test area (2 to 20 km from the head, 800 to 10,000 m
high), so every flight stays where the system can see it.

Same file format as Rafay's flights: traj_extreme_NNN.csv, columns t,x,y,z,vx,vy,vz, 0.1 s steps, ENU metres, origin =
pan-tilt head. Written into Robotics/flights/trajectories/test/ (ignored by git), so the demos can use them by name:
  python3 Robotics/scripts/make_extreme_flights.py                 # 10 flights, 150 s each, seeds 1..10
  bash Robotics/scripts/run_compare.sh extreme_001                 # AI and Kalman on the first one
Same seed -> the same flight.

Training data (the AI was trained only on smooth flights, so it falls behind in hard manoeuvres):
  python3 Robotics/scripts/make_extreme_flights.py --train         # 500 training flights + a mixed training folder
    train/extreme/  500 extreme flights, each with its own difficulty (max turn rate 4 to 20 deg/s), seeds 2001..2500
    train/mixed/    the 500 normal training flights + these 500, under shuffled names (traj_mix_NNNN_<kind>.csv) so
                    that the last 50 (the validation flights of train_ai_predictor.py) are about half of each.
  Train on it:  python3 Robotics/ros2_ws/src/predictors/training/train_ai_predictor.py \
                  --train Robotics/flights/trajectories/train/mixed --test Robotics/flights/trajectories/test --out ~/ai_predictor_mixed.pt
Test flights use seeds 1001.., training flights 2001..: they never overlap.

Near flights (--near): the aircraft stays 1.5 to 6 km from the head (300 to 3,000 m high, 80 to 250 m/s):
  calm   airliner-like: turns of 0.5 to 3 deg/s for 5 to 20 s, gentle climbs, slow speed changes
  extreme like the flights above (per-flight max turn 4 to 20 deg/s, climbs up to +-20 deg)
Both are steered back softly near the edges (the turn is rolled in, never an instant jump).
  python3 Robotics/scripts/make_extreme_flights.py --near           # test/traj_near_001..030 (odd = calm, even = extreme)
  python3 Robotics/scripts/make_extreme_flights.py --near --train   # train/near/ (500 calm + 500 extreme) and
                                                                    # train/mixed_extreme/ = normal + extreme + near, shuffled
Seeds: near test 3001..3030, near training 4001..5000 (never overlapping the other sets).
"""
import argparse
import math
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Robotics/flights/trajectories/test"
DT_SIM, DT_OUT = 0.01, 0.1
MAX_TURN, MAX_TURN_ACC = math.radians(20), math.radians(30)      # rad/s, rad/s^2
MAX_GAMMA, MAX_GAMMA_RATE = math.radians(30), math.radians(12)    # rad, rad/s
V_MIN, V_MAX, MAX_ACC = 120.0, 280.0, 25.0                         # m/s, m/s, m/s^2
R_MIN, R_MAX, Z_MIN, Z_MAX = 4000.0, 17000.0, 1500.0, 9000.0      # steer back inside these (hard limits 2-20 km, 0.8-10 km)


def toward(x, goal, step):
    return x + max(-step, min(step, goal - x))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def make_extreme_flight(seed, seconds=150.0, max_turn=MAX_TURN):
    """(N, 7) array t,x,y,z,vx,vy,vz of one extreme flight; max_turn in rad/s (the hardest turn it may fly)."""
    rng = np.random.default_rng(seed)
    r0, b0 = rng.uniform(7000, 13000), rng.uniform(-math.pi, math.pi)
    pos = np.array([r0 * math.cos(b0), r0 * math.sin(b0), rng.uniform(3500, 7000)])
    v, psi, gamma, omega = rng.uniform(160, 240), rng.uniform(-math.pi, math.pi), 0.0, 0.0
    goal_w, goal_g, goal_v, seg_end = 0.0, 0.0, v, 0.0
    rows, n_out = [], round(DT_OUT / DT_SIM)
    for k in range(int(round(seconds / DT_SIM)) + 1):
        t = k * DT_SIM
        if t >= seg_end:                       # new manoeuvre
            seg_end = t + rng.uniform(1.0, 4.0)
            goal_w = rng.choice([-1, 1]) * rng.uniform(0.3, 1.0) * max_turn if rng.random() < 0.8 else 0.0
            goal_g = rng.uniform(-MAX_GAMMA, MAX_GAMMA)
            goal_v = rng.uniform(V_MIN, V_MAX)
        # keep inside the test area: turn toward the centre / away from the head, climb or dive back
        r, bearing = math.hypot(pos[0], pos[1]), math.atan2(pos[1], pos[0])
        w, g = goal_w, goal_g
        if r > R_MAX or r < R_MIN:
            want = wrap((bearing + math.pi) - psi) if r > R_MAX else wrap(bearing - psi)
            w = math.copysign(max(max_turn, math.radians(6)), want) if abs(want) > math.radians(20) else 0.0
        if pos[2] < Z_MIN:
            g = abs(goal_g) + math.radians(10)
        elif pos[2] > Z_MAX:
            g = -abs(goal_g) - math.radians(10)
        omega = toward(omega, max(-MAX_TURN, min(MAX_TURN, w)), MAX_TURN_ACC * DT_SIM)
        gamma = toward(gamma, max(-MAX_GAMMA, min(MAX_GAMMA, g)), MAX_GAMMA_RATE * DT_SIM)
        v = toward(v, goal_v, MAX_ACC * DT_SIM)
        vel = v * np.array([math.cos(gamma) * math.cos(psi), math.cos(gamma) * math.sin(psi), math.sin(gamma)])
        if k % n_out == 0:
            rows.append([round(t, 1), *pos, *vel])
        pos = pos + vel * DT_SIM
        psi = wrap(psi + omega * DT_SIM)
    return np.array(rows)


def describe(f):
    """Max turn rate (deg/s), max sideways acceleration (g), altitude range, speed range, distance range."""
    v = f[:, 4:7]
    heading = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    turn = np.degrees(np.abs(np.diff(heading))) / DT_OUT
    acc = np.linalg.norm(np.diff(v, axis=0), axis=1) / DT_OUT / 9.81
    r = np.linalg.norm(f[:, 1:3], axis=1)
    sp = np.linalg.norm(v, axis=1)
    return (f"turns up to {turn.max():4.1f} deg/s, up to {acc.max():3.1f} g, altitude {f[:, 3].min():5.0f}-{f[:, 3].max():5.0f} m, "
            f"speed {sp.min():3.0f}-{sp.max():3.0f} m/s, distance {r.min() / 1000:4.1f}-{r.max() / 1000:4.1f} km")


def write(f, name):
    r = np.linalg.norm(f[:, 1:3], axis=1)
    assert r.min() > 2000 and r.max() < 20000 and f[:, 3].min() > 800 and f[:, 3].max() < 10000, f"{name} left the area"
    np.savetxt(name, f, delimiter=",", header="t,x,y,z,vx,vy,vz", comments="", fmt=["%.1f"] + ["%.3f"] * 6)


def make_training_set(n, seconds):
    train = OUT.parent / "train"
    normal = sorted(train.glob("traj_*.csv"))
    if not normal:
        raise SystemExit("no normal training flights: run  python3 Robotics/flights/make_flights.py --batch")
    ext, mix = train / "extreme", train / "mixed"
    for d in (ext, mix):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    turns = []
    for i in range(1, n + 1):
        seed = 2000 + i
        max_turn = math.radians(np.random.default_rng(seed + 10 ** 6).uniform(4.0, 20.0))   # this flight's difficulty
        turns.append(math.degrees(max_turn))
        write(make_extreme_flight(seed, seconds, max_turn), ext / f"traj_extreme_{i:03d}.csv")
    files = normal + sorted(ext.glob("traj_*.csv"))
    order = np.random.default_rng(7).permutation(len(files))
    for k, j in enumerate(order):
        kind = files[j].stem.split("_")[1]
        shutil.copyfile(files[j], mix / f"traj_mix_{k:04d}_{kind}.csv")
    val = sorted(mix.glob("traj_*.csv"))[-50:]
    n_ext = sum("_extreme" in v.name for v in val)
    print(f"{n} extreme training flights in {ext} (max turn rate {min(turns):.0f} to {max(turns):.0f} deg/s)")
    print(f"{len(files)} flights in {mix} ({len(normal)} normal + {n} extreme); "
          f"validation (last 50): {n_ext} extreme, {50 - n_ext} normal")


# ---- near flights: 1.5 to 6 km from the head -------------------------------------------------------------------
NEAR_R = (1500.0, 6000.0)            # hard limits (m), checked when written
NEAR_Z = (300.0, 3000.0)
NEAR_SOFT_R = (2600.0, 4300.0)       # start steering back outside these
NEAR_SOFT_Z = (800.0, 2400.0)


def make_near_flight(seed, seconds=150.0, calm=True, max_turn=None):
    """(N, 7) array of one near flight (see the module doc). Same seed and arguments -> the same flight.
    calm: airliner-like; else manoeuvring with max_turn (rad/s, default drawn per flight from 4 to 20 deg/s).
    A flight that would still leave the area is drawn again from a derived seed (deterministic)."""
    for attempt in range(50):
        f = _near_try(seed * 100 + attempt, seconds, calm, max_turn)
        r = np.linalg.norm(f[:, 1:3], axis=1)
        if r.min() > NEAR_R[0] + 50 and r.max() < NEAR_R[1] - 50 and f[:, 3].min() > NEAR_Z[0] + 30 \
                and f[:, 3].max() < NEAR_Z[1] - 30:
            return f
    raise RuntimeError(f"near flight seed {seed}: could not keep it inside the area")


def _near_try(seed, seconds, calm, max_turn):
    rng = np.random.default_rng(seed)
    if calm:
        max_turn = math.radians(3.0)
        v_lo, v_hi, acc, g_max, g_rate, turn_acc = 80.0, 180.0, 2.0, math.radians(5), math.radians(2), math.radians(2)
        edge_turn = math.radians(4.5)
    else:
        if max_turn is None:
            max_turn = math.radians(rng.uniform(4.0, 20.0))
        v_lo, v_hi, acc, g_max, g_rate, turn_acc = 100.0, 250.0, 20.0, math.radians(20), MAX_GAMMA_RATE, MAX_TURN_ACC
        edge_turn = max(max_turn, math.radians(10.0))
    r0, b0 = rng.uniform(3000, 4000), rng.uniform(-math.pi, math.pi)
    pos = np.array([r0 * math.cos(b0), r0 * math.sin(b0), rng.uniform(1000, 2200)])
    v = rng.uniform(v_lo, v_hi)
    psi = wrap(b0 + rng.choice([-1, 1]) * math.pi / 2 + rng.uniform(-0.5, 0.5))   # start roughly across the head
    gamma, omega, goal_w, goal_g, goal_v, seg_end = 0.0, 0.0, 0.0, 0.0, v, 0.0
    rows, n_out = [], round(DT_OUT / DT_SIM)
    for k in range(int(round(seconds / DT_SIM)) + 1):
        t = k * DT_SIM
        if t >= seg_end:                       # new manoeuvre
            if calm:
                seg_end = t + rng.uniform(5.0, 20.0)
                goal_w = rng.choice([-1, 1]) * rng.uniform(0.5, 3.0) * math.pi / 180 if rng.random() < 0.6 else 0.0
            else:
                seg_end = t + rng.uniform(1.0, 4.0)
                goal_w = rng.choice([-1, 1]) * rng.uniform(0.3, 1.0) * max_turn if rng.random() < 0.8 else 0.0
            goal_g = rng.uniform(-g_max, g_max)
            goal_v = rng.uniform(v_lo, v_hi)
        r, bearing = math.hypot(pos[0], pos[1]), math.atan2(pos[1], pos[0])
        w, g = goal_w, goal_g
        rel = wrap(psi - bearing)              # heading relative to "straight away from the head"
        # soft edges: the further out (in), the more the wanted heading points in (out); 90 deg = flying across
        if r > NEAR_SOFT_R[1]:
            want = math.pi / 2 + min(math.pi / 2, (r - NEAR_SOFT_R[1]) / 1000.0 * math.pi / 2)
        elif r < NEAR_SOFT_R[0]:
            want = math.pi / 2 - min(math.pi / 2, (NEAR_SOFT_R[0] - r) / 800.0 * math.pi / 2)
        else:
            want = None
        if want is not None:
            target = math.copysign(want, rel) if abs(rel) > 1e-6 else want
            err = target - rel
            if (r > NEAR_SOFT_R[1] and abs(rel) < want) or (r < NEAR_SOFT_R[0] and abs(rel) > want):
                w = max(-edge_turn, min(edge_turn, 2.0 * err))
        if pos[2] < NEAR_SOFT_Z[0]:
            g = max(abs(goal_g), math.radians(3)) + (NEAR_SOFT_Z[0] - pos[2]) / 200.0 * math.radians(3)
        elif pos[2] > NEAR_SOFT_Z[1]:
            g = -max(abs(goal_g), math.radians(3)) - (pos[2] - NEAR_SOFT_Z[1]) / 200.0 * math.radians(3)
        omega = toward(omega, max(-edge_turn, min(edge_turn, w)), turn_acc * DT_SIM)
        gamma = toward(gamma, max(-g_max, min(g_max, g)), g_rate * DT_SIM)
        v = toward(v, goal_v, acc * DT_SIM)
        vel = v * np.array([math.cos(gamma) * math.cos(psi), math.cos(gamma) * math.sin(psi), math.sin(gamma)])
        if k % n_out == 0:
            rows.append([round(t, 1), *pos, *vel])
        pos = pos + vel * DT_SIM
        psi = wrap(psi + omega * DT_SIM)
    return np.array(rows)


def write_near(f, name):
    r = np.linalg.norm(f[:, 1:3], axis=1)
    assert r.min() > NEAR_R[0] and r.max() < NEAR_R[1] and f[:, 3].min() > NEAR_Z[0] and f[:, 3].max() < NEAR_Z[1], \
        f"{name} left the near area"
    np.savetxt(name, f, delimiter=",", header="t,x,y,z,vx,vy,vz", comments="", fmt=["%.1f"] + ["%.3f"] * 6)


def make_near_test(n, seconds, out):
    out.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        calm = i % 2 == 1
        f = make_near_flight(3000 + i, seconds, calm=calm)
        name = out / f"traj_near_{i:03d}.csv"
        write_near(f, name)
        print(f"{name.name} ({'calm' if calm else 'extreme'}): {describe(f)}")


def make_near_training_set(n, seconds):
    """train/near/: n calm + n extreme near flights; train/mixed_extreme/: normal + extreme + near, shuffled names."""
    train = OUT.parent / "train"
    normal = sorted(train.glob("traj_*.csv"))
    ext = sorted((train / "extreme").glob("traj_*.csv"))
    if not normal or not ext:
        raise SystemExit("make the normal (make_flights.py --batch) and extreme (--train) training flights first")
    near, mix = train / "near", train / "mixed_extreme"
    for d in (near, mix):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for i in range(1, n + 1):
        write_near(make_near_flight(4000 + i, seconds, calm=True), near / f"traj_nearcalm_{i:03d}.csv")
        write_near(make_near_flight(4500 + i, seconds, calm=False), near / f"traj_nearextreme_{i:03d}.csv")
    files = normal + ext + sorted(near.glob("traj_*.csv"))
    order = np.random.default_rng(8).permutation(len(files))
    for k, j in enumerate(order):
        kind = files[j].stem.split("_")[1]
        shutil.copyfile(files[j], mix / f"traj_mix_{k:04d}_{kind}.csv")
    val = sorted(mix.glob("traj_*.csv"))[-50:]
    kinds = {}
    for v in val:
        kinds[v.stem.split("_")[-1]] = kinds.get(v.stem.split("_")[-1], 0) + 1
    print(f"{2 * n} near training flights in {near}; {len(files)} flights in {mix}; validation (last 50): {kinds}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=None, help="flights (default 10 test flights, or 500 with --train)")
    ap.add_argument("--seconds", type=float, default=150.0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--train", action="store_true", help="make the training flights and the mixed training folder")
    ap.add_argument("--near", action="store_true", help="near flights, 1.5-6 km (with --train: train/near + mixed_extreme)")
    a = ap.parse_args()
    if a.near:
        if a.train:
            if a.n and a.n > 500:
                raise SystemExit("--near --train: at most 500 per kind (seeds 4001..4500 calm, 4501..5000 extreme)")
            make_near_training_set(a.n or 500, a.seconds)
        else:
            make_near_test(a.n or 30, a.seconds, Path(a.out))
        return
    if a.train:
        make_training_set(a.n or 500, a.seconds)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(1, (a.n or 10) + 1):
        f = make_extreme_flight(seed=1000 + i, seconds=a.seconds)
        name = out / f"traj_extreme_{i:03d}.csv"
        write(f, name)
        print(f"{name.name}: {describe(f)}")


if __name__ == "__main__":
    main()
