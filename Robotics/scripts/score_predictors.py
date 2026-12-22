"""Prediction accuracy of the AI and the Kalman filter on the same flights and the same noisy radar points (Jasim).

No ROS, no head: only the predictions. Each prediction made from the measurement at time t is scored against the
real position at t + lead ("no prediction" = aiming at the newest radar point, scored the same way;
"raw radar (now)" = the radar point against the aircraft at the same moment, for reference). Also scores the plain
average of the two predictions (an AI + Kalman blend). Works with the old single-lead model (v1) and the new
multi-horizon model (v2, see predictors/ai_model.py).

  python3 Robotics/scripts/score_predictors.py --kinds extreme              # the extreme flights, 0.3 s ahead
  python3 Robotics/scripts/score_predictors.py --kinds turn,waypoint,random --lead 1.0 --model ~/ai_predictor_extreme.pt

Horizon table (v2 model): every horizon on the normal (100), extreme (50) and near (30) test flights, AI vs Kalman
vs no prediction; RMS error (m), RMS pointing-angle error seen from the head (deg), accuracy (% within 20 m), and the
recommended display horizon:
  python3 Robotics/scripts/score_predictors.py --table --model ~/ai_predictor_extreme.pt --old-model ~/ai_predictor.pt \
          --out horizon_table_extreme.md
The --old-model (the baseline, e.g. ~/ai_predictor.pt) is scored at 0.3 s on the same flights and noise seeds.
Test flights are read from --test-dir (default Robotics/flights/trajectories/test).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Robotics/ros2_ws/src/predictors"))
from predictors.ai_model import DT, features_torch, load_model, model_horizons_s  # noqa: E402
from predictors.aircraft_kalman import AircraftKalman  # noqa: E402

HIT_M = 20.0
TEST_DIR = ROOT / "Robotics/flights/trajectories/test"
WARMUP = 30          # skip the first 3 s (the AI needs up to 3 s of measurements)
TABLE_H = (0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
SETS = {"normal": ("straight", "turn", "climb", "waypoint", "random"), "extreme": ("extreme",), "near": ("near",)}


@torch.no_grad()
def predict_ai(model, meas, device="cpu"):
    """AI predictions for every step i >= window-1 (row i uses measurements i-window+1..i).
    Returns (N, H, 3) positions at model_horizons_s(model); NaN before the window is full."""
    W = model.window
    win = np.lib.stride_tricks.sliding_window_view(meas, (W, 3))[:, 0]          # (N-W+1, W, 3)
    x = features_torch(torch.from_numpy(win.astype(np.float32)).to(device))
    out = torch.cat([model.displacement_m(x[i:i + 8192]) for i in range(0, len(x), 8192)]).cpu().numpy()
    pred = np.full((len(meas), out.shape[1], 3), np.nan)
    pred[W - 1:] = win[:, -1:, :] + out
    return pred


def kalman_states(t, meas, sigma):
    """Kalman position and velocity after each measurement: (N, 3), (N, 3). Prediction at lead L = pos + vel * L."""
    kf, pos, vel = AircraftKalman(sigma), np.zeros_like(meas), np.zeros_like(meas)
    for i in range(len(t)):
        kf.update(t[i], meas[i])
        pos[i], vel[i] = kf.state[0], kf.state[1]
    return pos, vel


def predict_kalman(t, meas, sigma, lead_s=0.3):
    pos, vel = kalman_states(t, meas, sigma)
    return pos + vel * lead_s


def ai_at(model, pred, lead_s):
    """Column of predict_ai output for lead_s, or None if the model has no output at that lead."""
    hs = model_horizons_s(model)
    k = int(np.argmin(abs(hs - lead_s)))
    return pred[:, k] if abs(hs[k] - lead_s) < 1e-6 else None


def angle_deg(a, b):
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def summary(e, a=None):
    e = np.concatenate(e)
    out = {"rms": float(np.sqrt(np.mean(e ** 2))), "p95": float(np.percentile(e, 95)), "worst": float(e.max()),
           "acc": float(100 * np.mean(e <= HIT_M))}
    if a is not None:
        out["ang"] = float(np.sqrt(np.mean(np.concatenate(a) ** 2)))
    return out


def files_for(kinds, per_kind=None):
    files = []
    for kind in kinds:
        fs = sorted(Path(TEST_DIR).glob(f"traj_{kind}_*.csv"))
        files += fs[:per_kind] if per_kind else fs
    return files


def score_lead(a, model, device):
    """The original report: one lead time, one set of flights."""
    errs = {"raw radar (now)": [], "no prediction": [], "AI": [], "Kalman": [], "AI + Kalman average": []}
    files = files_for(a.kinds.split(","), a.per_kind)
    L = round(a.lead / DT)
    for f in files:
        d = np.loadtxt(f, delimiter=",", skiprows=1)
        t, true = d[:, 0], d[:, 1:4]
        for s in range(a.seeds):
            meas = true + np.random.default_rng(s).normal(0, a.noise, true.shape)
            ai = ai_at(model, predict_ai(model, meas, device), a.lead)
            if ai is None:
                raise SystemExit(f"this model predicts {model_horizons_s(model)} s ahead, not {a.lead} s")
            kf = predict_kalman(t, meas, a.noise, a.lead)
            target = true[WARMUP + L:]
            sl = slice(WARMUP, len(t) - L)
            for name, p in (("raw radar (now)", None), ("no prediction", meas[sl]), ("AI", ai[sl]), ("Kalman", kf[sl]),
                            ("AI + Kalman average", (ai[sl] + kf[sl]) / 2)):
                if p is None:
                    e = np.linalg.norm(meas[sl] - true[sl], axis=1)
                else:
                    e = np.linalg.norm(p - target, axis=1)
                errs[name].append(e)
    print(f"{len(files)} flights ({a.kinds}) x {a.seeds} noise seeds, noise {a.noise} m, predictions {a.lead} s ahead, "
          f"first 3 s skipped")
    print(f"{'':22s} {'RMS error':>10s} {'95% within':>11s} {'worst':>8s} {'accuracy (<= 20 m)':>19s}")
    for name, e in errs.items():
        s = summary(e)
        print(f"{name:22s} {s['rms']:8.1f} m {s['p95']:9.1f} m {s['worst']:6.0f} m {s['acc']:17.1f} %")


def table_errors(models, files, horizons, seeds, noise, device):
    """errors[(method, h)] = (list of distance errors, list of angle errors) over the flights.
    methods: one per model name in models (dict), plus 'Kalman' and 'no prediction'."""
    errs = {}
    for f in files:
        d = np.loadtxt(f, delimiter=",", skiprows=1)
        t, true = d[:, 0], d[:, 1:4]
        for s in range(seeds):
            meas = true + np.random.default_rng(s).normal(0, noise, true.shape)
            kpos, kvel = kalman_states(t, meas, noise)
            preds = {name: (m, predict_ai(m, meas, device)) for name, m in models.items()}
            for h in horizons:
                L = round(h / DT)
                if len(t) - L <= WARMUP:
                    continue
                sl, target = slice(WARMUP, len(t) - L), true[WARMUP + L:]
                cands = [("Kalman", kpos[sl] + kvel[sl] * h), ("no prediction", meas[sl])]
                for name, (m, pr) in preds.items():
                    col = ai_at(m, pr, h)
                    if col is not None:
                        cands.append((name, col[sl]))
                for name, p in cands:
                    e, an = errs.setdefault((name, h), ([], []))
                    e.append(np.linalg.norm(p - target, axis=1))
                    an.append(angle_deg(p, target))
    return errs


def run_table(a, model, device):
    models = {"AI": model}
    if a.old_model:
        old, _ = load_model(a.old_model)
        models["AI old (v1)"] = old.to(device)
    lines = ["# AI path prediction vs Kalman vs no prediction, by horizon",
             "",
             f"Noise {a.noise} m, {a.seeds} noise seed(s) per flight, first 3 s of each flight skipped. "
             f"RMS = root-mean-square distance error; angle = RMS pointing error seen from the head; "
             f"acc = % of predictions within {HIT_M:.0f} m.",
             ""]
    all_errs = {}
    for set_name, kinds in SETS.items():
        files = files_for(kinds)
        if not files:
            continue
        errs = table_errors(models, files, TABLE_H, a.seeds, a.noise, device)
        all_errs[set_name] = errs
        lines += [f"## {set_name} test flights ({len(files)})", "",
                  "| horizon | AI RMS m | AI angle deg | AI acc % | Kalman RMS m | Kalman angle deg | Kalman acc % "
                  "| none RMS m | none angle deg | none acc % |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for h in TABLE_H:
            row = [f"{h:g} s"]
            for name in ("AI", "Kalman", "no prediction"):
                if (name, h) in errs:
                    s = summary(*errs[(name, h)])
                    row += [f"{s['rms']:.1f}", f"{s['ang']:.3f}", f"{s['acc']:.0f}"]
                else:
                    row += ["-", "-", "-"]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # side by side at the steering lead: old model (baseline), new model, Kalman, no prediction
    lead = 0.3
    lines += [f"## Side by side at the steering lead ({lead} s)", "",
              "| test flights | predictor | RMS m | angle deg | 95% within m | worst m | acc % |",
              "|---|---|---|---|---|---|---|"]
    names = [("AI old (v1)", "OLD model (baseline, 2 s window)"), ("AI", "NEW model (ai predictor extreme, 3 s window)"),
             ("Kalman", "Kalman filter"), ("no prediction", "no prediction")]
    for set_name, errs in all_errs.items():
        for key, label in names:
            if (key, lead) in errs:
                s_ = summary(*errs[(key, lead)])
                lines.append(f"| {set_name} | {label} | {s_['rms']:.1f} | {s_['ang']:.3f} | {s_['p95']:.1f} | "
                             f"{s_['worst']:.0f} | {s_['acc']:.0f} |")
    lines.append("")

    # recommendation: judged on the realistic flights, normal and near, each on its own
    real = [n for n in ("normal", "near") if n in all_errs]
    lines += ["## Recommended display horizon", "",
              f"Criterion: the longest horizon where the AI's median error is within {HIT_M:.0f} m (accuracy >= "
              f"{a.min_acc:.0f} %) on the {' and on the '.join(real)} test flights, each on its own. {HIT_M:.0f} m is "
              f"about one aircraft length, so the predicted point lands on the aircraft at least half of the time. "
              f"The last columns say whether the AI is more accurate (RMS m) than the Kalman filter at that horizon.",
              "",
              "| horizon | " + " | ".join(f"AI acc % {n}" for n in real) + " | meets | "
              + " | ".join(f"AI vs Kalman {n}" for n in all_errs) + " |",
              "|---|" + "---|" * (len(real) + 1 + len(all_errs))]
    best = None
    for h in TABLE_H:
        accs = [summary(*all_errs[n][("AI", h)])["acc"] for n in real]
        ok = all(x >= a.min_acc for x in accs)
        if ok and (best is None or h > best):
            best = h
        vs = []
        for n, errs in all_errs.items():
            ai_r, kf_r = summary(*errs[("AI", h)])["rms"], summary(*errs[("Kalman", h)])["rms"]
            vs.append(f"{'AI' if ai_r < kf_r else 'Kalman'} better ({ai_r:.0f} vs {kf_r:.0f} m)")
        lines.append(f"| {h:g} s | " + " | ".join(f"{x:.0f}" for x in accs) + f" | {'yes' if ok else 'no'} | "
                     + " | ".join(vs) + " |")
    lines += ["", f"**Recommended path_horizon_s: {best if best is not None else 'none'}**", ""]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text)
        print("saved", Path(a.out).resolve())


def main():
    global TEST_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", default="extreme")
    ap.add_argument("--per-kind", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=None, help="noise seeds per flight (default 3, or 2 with --table)")
    ap.add_argument("--noise", type=float, default=10.0)
    ap.add_argument("--lead", type=float, default=0.3, help="seconds ahead (v1 model: only its own lead)")
    ap.add_argument("--model", default=str(Path.home() / "ai_predictor.pt"))
    ap.add_argument("--table", action="store_true", help="horizon table on the normal, extreme and near test flights")
    ap.add_argument("--old-model", default=None, help="with --table: also score this v1 model at 0.3 s")
    ap.add_argument("--min-acc", type=float, default=50.0,
                    help="with --table: recommendation = longest horizon with at least this %% within 20 m")
    ap.add_argument("--out", default=None, help="with --table: also write the table to this markdown file")
    ap.add_argument("--test-dir", default=str(TEST_DIR), help="folder with the traj_*.csv test flights")
    a = ap.parse_args()
    TEST_DIR = Path(a.test_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    model, _ = load_model(a.model)
    model = model.to(device).eval()
    if a.table:
        a.seeds = a.seeds or 2
        run_table(a, model, device)
    else:
        a.seeds = a.seeds or 3
        score_lead(a, model, device)


if __name__ == "__main__":
    main()
