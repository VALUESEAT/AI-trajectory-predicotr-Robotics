"""Train the AI trajectory predictor (Jasim). Runs on Colab (GPU) or a laptop (GPU if there is one, else CPU).

  # v2 (default): the whole future path, 0.1 s to --horizon-max (5 s) ahead, from a 3 s window
  python train_ai_predictor.py --train <Robotics/flights/trajectories/train/mixed_extreme> \
         --test <Robotics/flights/trajectories/test> --out ai_predictor_extreme.pt
  # v1 (old): one lead time, e.g. the original 0.3 s model with a 2 s window
  python train_ai_predictor.py --train ... --test ... --out ai_predictor.pt --lead-s 0.3 --window 20

Training windows are built from the true flights; noise is added on the fly (--sigma, default 10 m),
so the model learns to predict the TRUE future from NOISY history.
The last 50 training flights are validation (early stopping). The test flights are used once, at the end.
Loss (v2): mean squared error of the scaled displacement, with the short horizons (<= --short-s, default 0.5 s,
the ones the head steers with) weighted --short-weight (default 3) times more.
Reports position RMSE (m) and pointing-angle RMSE (deg, from the origin = pan-tilt head).
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from predictors.ai_model import (DT, LEAD_S, OUT_SCALE, WINDOW, AircraftGRU,  # noqa: E402
                                 features_torch, out_scales, save_checkpoint)

REPORT_S = (0.3, 0.5, 1.0, 2.0, 3.0, 5.0)     # horizons printed during training


def load_flights(folder):
    files = sorted(glob.glob(os.path.join(folder, "traj_*.csv")))
    if not files:
        raise FileNotFoundError(f"no traj_*.csv files in {folder}")
    return [np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)[:, 1:4] for f in files]   # x,y,z metres


def make_index(flights, lead_steps, window=WINDOW):
    """Concatenate flights. g = index of the newest measurement of each sample; the window and every target up to
    lead_steps ahead stay in one flight."""
    P = np.concatenate(flights).astype(np.float32)
    starts = np.cumsum([0] + [len(f) for f in flights])
    g = []
    for s, f in zip(starts[:-1], flights):
        g.extend(range(s + window - 1, s + len(f) - lead_steps))
    return P, np.array(g, dtype=np.int64)


def make_batch(P, g, sigma, steps, scales, window, device):
    """Noisy windows (B, window, 3) and targets (B, H, 3) = (true future - newest measurement) / scale per horizon.
    steps, scales: (H,) tensors. sigma: a number, or (lo, hi) to draw a noise level per sample."""
    offs = torch.arange(-window + 1, 1, device=device)
    win = P[g[:, None] + offs[None, :]]
    if isinstance(sigma, tuple):
        sig = torch.empty(len(g), 1, 1, device=device).uniform_(sigma[0], sigma[1])
    else:
        sig = sigma
    meas = win + sig * torch.randn(win.shape, device=device)
    target = (P[g[:, None] + steps[None, :]] - meas[:, -1:, :]) / scales[None, :, None]
    return meas, target


def angle_deg(a, b):
    """Angle in degrees between position vectors a and b (rows), seen from the origin (the head)."""
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


@torch.no_grad()
def model_errors(model, P, g, sigma, steps, scales, device, weights=None, seed=0):
    """Per horizon: (position RMSE m (H,), pointing-angle RMSE deg (H,), weighted scaled MSE = the loss)."""
    torch.manual_seed(seed)
    model.eval()
    H = len(steps)
    pos_se, ang_se, loss, n = np.zeros(H), np.zeros(H), 0.0, 0
    for i in range(0, len(g), 8192):
        gi = g[i:i + 8192]
        meas, target = make_batch(P, gi, sigma, steps, scales, model.window, device)
        out = model(features_torch(meas))
        se = (out - target) ** 2
        loss += float((se.mean(dim=2) * (weights if weights is not None else 1.0)).mean(dim=1).sum())
        pred = (meas[:, -1:, :] + out * scales[None, :, None]).double().cpu().numpy()
        truth = P[gi[:, None] + steps[None, :]].double().cpu().numpy()
        pos_se += ((pred - truth) ** 2).sum(2).sum(0)
        ang_se += (angle_deg(pred, truth) ** 2).sum(0)
        n += len(gi)
    return np.sqrt(pos_se / n), np.sqrt(ang_se / n), loss / n


def baseline_errors(P, g, sigma, lead_steps, window, seed=0):
    """Reference predictors on the same noisy windows, numpy.
    hold = newest measurement as-is (no predictor); cv = straight-line fit over the last 5 measurements,
    extrapolated (a quick stand-in for Marwa's Kalman filter, not the real thing)."""
    rng = np.random.default_rng(seed)
    gb = g[:, None] + np.arange(-window + 1, 1)[None, :]
    meas = P[gb].astype(np.float64) + sigma * rng.standard_normal((len(g), window, 3))
    truth = P[g + lead_steps].astype(np.float64)
    k = 5
    tt = np.arange(k) * DT
    tc = tt - tt.mean()
    last = meas[:, -k:]
    slope = (tc[None, :, None] * (last - last.mean(1, keepdims=True))).sum(1) / (tc ** 2).sum()
    cv = last.mean(1) + slope * (tt[-1] + lead_steps * DT - tt.mean())
    out = {}
    for name, p in (("hold", meas[:, -1]), ("cv", cv)):
        out[name + "_rmse_m"] = float(np.sqrt(((p - truth) ** 2).sum(1).mean()))
        out[name + "_angle_deg"] = float(np.sqrt(np.mean(angle_deg(p, truth) ** 2)))
    return out


def horizon_setup(args):
    """(steps list, scales list, loss weights list) for v1 (--lead-s) or v2 (--horizon-max)."""
    if args.lead_s:
        return [round(args.lead_s / DT)], [OUT_SCALE], [1.0]
    steps = list(range(1, round(args.horizon_max / DT) + 1))
    w = np.array([args.short_weight if s * DT <= args.short_s + 1e-9 else 1.0 for s in steps])
    return steps, out_scales(steps), [float(x) for x in w / w.mean()]


def fmt_h(steps, values, unit):
    hs = np.array(steps) * DT
    return " ".join(f"{h:g}s {values[int(np.argmin(abs(hs - h)))]:.2f}{unit}" for h in REPORT_S
                    if hs.min() - 1e-6 <= h <= hs.max() + 1e-6)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    steps, scales, weights = horizon_setup(args)
    max_steps = max(steps)
    steps_t = torch.tensor(steps, device=device)
    scales_t = torch.tensor(scales, dtype=torch.float32, device=device)
    weights_t = torch.tensor(weights, dtype=torch.float32, device=device)

    flights = load_flights(args.train)
    n_val = min(50, max(1, len(flights) // 10))
    P_tr, g_tr = make_index(flights[:-n_val], max_steps, args.window)
    P_va, g_va = make_index(flights[-n_val:], max_steps, args.window)
    P_tr_t, g_tr_t = torch.from_numpy(P_tr).to(device), torch.from_numpy(g_tr).to(device)
    P_va_t, g_va_t = torch.from_numpy(P_va).to(device), torch.from_numpy(g_va).to(device)
    print(f"horizons {steps[0] * DT:g}-{max_steps * DT:g} s ({len(steps)}) | window {args.window} | "
          f"train {len(flights) - n_val} flights ({len(g_tr)} windows) | val {n_val} flights | device {device}")

    model = AircraftGRU(hidden=args.hidden, layers=args.layers, window=args.window, steps=steps,
                        scales=scales).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=args.lr_patience)
    sigma = tuple(args.sigma_range) if args.sigma_range else args.sigma
    best, best_state, bad, history, t_start = float("inf"), None, 0, [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(g_tr_t), device=device)
        if args.samples_per_epoch:
            perm = perm[:args.samples_per_epoch]
        total, n_steps = 0.0, 0
        for i in range(0, len(perm), args.batch):
            meas, target = make_batch(P_tr_t, g_tr_t[perm[i:i + args.batch]], sigma, steps_t, scales_t,
                                      args.window, device)
            loss = (((model(features_torch(meas)) - target) ** 2).mean(dim=2) * weights_t).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()); n_steps += 1
        val_pos, val_ang, val_loss = model_errors(model, P_va_t, g_va_t, args.sigma, steps_t, scales_t, device,
                                                  weights_t)
        sched.step(val_loss)
        history.append({"epoch": ep, "train_loss": total / n_steps, "val_loss": val_loss,
                        "val_rmse_m": [float(v) for v in val_pos], "val_angle_deg": [float(v) for v in val_ang]})
        print(f"epoch {ep:02d} train {total / n_steps:.5f} val {val_loss:.5f} | val RMSE {fmt_h(steps, val_pos, 'm')} "
              f"| lr {opt.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f}s", flush=True)
        if val_loss < best:
            best, bad = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if args.out and args.save_best:      # keep the best model so far on disk (and on Drive with --copy-to)
                save_checkpoint(args.out, model, noise_sigma=args.sigma, val_loss=best, best_epoch=ep,
                                history=history, loss_weights=weights, partial=True)
                if args.copy_to:
                    shutil.copy(args.out, args.copy_to)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop")
                break
        if args.max_minutes and time.time() - t_start > 60 * args.max_minutes:
            print("time budget reached")
            break
    model.load_state_dict(best_state)
    best_val = history[int(np.argmin([h["val_loss"] for h in history]))]

    P_te, g_te = make_index(load_flights(args.test), max_steps, args.window)
    P_te_t, g_te_t = torch.from_numpy(P_te).to(device), torch.from_numpy(g_te).to(device)
    k_lead = int(np.argmin(abs(np.array(steps) * DT - LEAD_S))) if len(steps) > 1 else 0
    test = {}
    for sg in (2.0, 10.0, 25.0):   # the matrix noise levels
        pos, ang, _ = model_errors(model, P_te_t, g_te_t, sg, steps_t, scales_t, device, seed=1)
        test[f"ai_angle_deg_s{int(sg)}"] = float(ang[k_lead])     # at the steering lead (v1: its own lead)
        test[f"ai_rmse_m_s{int(sg)}"] = float(pos[k_lead])
        if sg == args.sigma:
            test["ai_rmse_m_per_horizon"] = [float(v) for v in pos]
            test["ai_angle_deg_per_horizon"] = [float(v) for v in ang]
            test.update(baseline_errors(P_te, g_te, sg, steps[k_lead], args.window, seed=1))
    print(f"TEST at {steps[k_lead] * DT:g} s: "
          f"{json.dumps({k: round(v, 4) for k, v in test.items() if not isinstance(v, list)})}")
    print(f"TEST RMSE per horizon (noise {args.sigma} m): {fmt_h(steps, test['ai_rmse_m_per_horizon'], 'm')}")
    print(f"training time {(time.time() - t_start) / 60:.1f} min")

    if args.out:
        meta = dict(noise_sigma=args.sigma, val_loss=best, val_rmse_m=best_val["val_rmse_m"][k_lead],
                    val_rmse_m_per_horizon=best_val["val_rmse_m"], test=test, history=history,
                    loss_weights=weights, train_folder=os.path.basename(os.path.normpath(args.train)))
        if len(steps) == 1:
            meta.update(lead_s=steps[0] * DT, lead_steps=steps[0])
        save_checkpoint(args.out, model.cpu(), **meta)
        print("saved", os.path.abspath(args.out))
        if args.copy_to:
            shutil.copy(args.out, args.copy_to)
            print("copied to", args.copy_to)
    return test


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="ai_predictor_extreme.pt")
    ap.add_argument("--horizon-max", type=float, default=5.0, help="v2: predict the path up to this far ahead (s)")
    ap.add_argument("--lead-s", type=float, default=None, help="v1: predict only this far ahead (s), e.g. 0.3")
    ap.add_argument("--window", type=int, default=WINDOW, help="measurements in the input (30 = 3 s)")
    ap.add_argument("--short-s", type=float, default=0.5, help="v2: horizons up to this are weighted more")
    ap.add_argument("--short-weight", type=float, default=3.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr-patience", type=int, default=2, help="halve the learning rate after this many bad epochs")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this much training time (0 = no limit)")
    ap.add_argument("--samples-per-epoch", type=int, default=0, help="random windows per epoch (0 = all)")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=10.0, help="measurement noise, m (training and baseline eval)")
    ap.add_argument("--sigma-range", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                    help="train with a random noise level per sample in [LO, HI] m instead of --sigma")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for torch (the laptop is often busy)")
    ap.add_argument("--cpu", action="store_true", help="train on the CPU even if there is a GPU")
    ap.add_argument("--save-best", action="store_true", help="write --out after every better epoch (not only at the end)")
    ap.add_argument("--copy-to", default=None, help="also copy --out here (file or folder, e.g. on Google Drive)")
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
