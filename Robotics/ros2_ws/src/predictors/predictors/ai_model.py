"""AI trajectory predictor (Jasim): model, input features and inference. No ROS here, so it can be tested alone.

Task: given the last `window` noisy position measurements of an aircraft (10 Hz, ENU metres), predict where the
aircraft will be after the newest measurement.

Two model formats, both loaded by load_model():
  v1 (old, e.g. ~/ai_predictor.pt): window 20 (2 s), ONE lead time (0.3 s), output scale 100 m.
  v2 (new, "ai predictor extreme"): window 30 (3 s), the whole future path at 0.1, 0.2, ... H_MAX = 5.0 s
                                    (50 points), output scale per horizon = OUT_BASE_M + OUT_SPEED_MPS * horizon.
Model: a 2-layer GRU reads the window and outputs the displacement from the newest measurement to each future
position. Predicting a displacement (not an absolute position) keeps the output small and easy to learn.

Use:  model, meta = load_model(path)
      predict_path(model, window)            -> (H, 3) positions at model_horizons_s(model)
      predict_position(model, window, 0.3)   -> (3,) position 0.3 s ahead (v1: only its own lead)
"""
import numpy as np
import torch
import torch.nn as nn

DT = 0.1                          # seconds between samples (Robotics/flights/README.md)
WINDOW = 30                       # v2 default: measurements in the input, 3 s of history
H_MAX = 5.0                       # v2 default: predict the path up to this far ahead (s)
H_STEPS = round(H_MAX / DT)       # 50 points
OUT_BASE_M = 30.0                 # v2 output scale at horizon h (s): OUT_BASE_M + OUT_SPEED_MPS * h metres
OUT_SPEED_MPS = 250.0
REL_SCALE = 100.0                 # m: positions relative to the newest measurement are divided by this
ABS_SCALE = 10_000.0              # m: absolute position (aircraft are 1.5-20 km away) is divided by this
IN_DIM = 6                        # per step: 3 relative + 3 absolute (the absolute part is the same every step)

# v1 (single lead) settings, kept so the old checkpoint still loads and the old training mode still works
V1_WINDOW = 20
LEAD_S = 0.3                      # v1 lead; also the default steering lead of the node
LEAD_STEPS = round(LEAD_S / DT)   # 3 samples
OUT_SCALE = 100.0                 # m: v1 output displacement is divided by this while training


def out_scales(steps):
    """Output scale (m) for each horizon step count (v2 rule)."""
    return [OUT_BASE_M + OUT_SPEED_MPS * s * DT for s in steps]


class AircraftGRU(nn.Module):
    """x: (batch, window, IN_DIM) features -> (batch, H, 3) displacement / out_scale (one row per horizon).

    steps: horizon of each output row in samples of DT (v1: (3,), v2: 1..50). scales: metres per output unit, per row.
    """

    def __init__(self, hidden=64, layers=2, window=WINDOW, steps=(LEAD_STEPS,), scales=(OUT_SCALE,)):
        super().__init__()
        self.window = int(window)
        self.steps = tuple(int(s) for s in steps)
        self.gru = nn.GRU(IN_DIM, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 3 * len(self.steps))
        self.register_buffer("scales", torch.tensor(list(scales), dtype=torch.float32), persistent=False)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1]).view(-1, len(self.steps), 3)

    def displacement_m(self, x):
        """Features -> (batch, H, 3) displacement in metres from the newest measurement."""
        return self(x) * self.scales[None, :, None]


def model_horizons_s(model):
    """Horizons (s) of the model's output rows."""
    return np.round(np.array(model.steps, dtype=np.float64) * DT, 6)


def features_torch(meas):
    """meas: (batch, window, 3) metres, oldest first -> (batch, window, IN_DIM) features."""
    last = meas[:, -1:, :]
    rel = (meas - last) / REL_SCALE
    ab = (last / ABS_SCALE).expand_as(meas)
    return torch.cat([rel, ab], dim=2)


def features(meas_window):
    """One window (window, 3) in metres -> (window, IN_DIM) float32 numpy array."""
    m = torch.as_tensor(np.asarray(meas_window, dtype=np.float32)).unsqueeze(0)
    return features_torch(m)[0].numpy()


def _tail(model, meas_window):
    m = np.asarray(meas_window, dtype=np.float64)
    if len(m) < model.window:
        raise ValueError(f"need {model.window} measurements, got {len(m)}")
    return m[-model.window:]


@torch.no_grad()
def predict_path(model, meas_window):
    """(H, 3) predicted ENU positions (m) at model_horizons_s(model) after the newest measurement.
    meas_window: (>= model.window, 3) metres, oldest first (only the newest model.window rows are used)."""
    model.eval()
    m = _tail(model, meas_window)
    x = features_torch(torch.as_tensor(m, dtype=torch.float32).unsqueeze(0))
    disp = model.displacement_m(x)[0].numpy().astype(np.float64)
    return m[-1] + disp


def predict_position(model, meas_window, lead_s=None):
    """Predicted ENU position (m) lead_s seconds after the newest measurement (default: LEAD_S for v2, the trained lead
    for v1). v2: any lead between the first and last horizon (linear between the 0.1 s points). v1: only its own lead."""
    hs = model_horizons_s(model)
    if lead_s is None:
        lead_s = hs[0] if len(hs) == 1 else LEAD_S
    lead_s = float(lead_s)
    if not hs[0] - 1e-6 <= lead_s <= hs[-1] + 1e-6:
        raise ValueError(f"lead {lead_s} s is outside this model's horizons {hs[0]:.1f}-{hs[-1]:.1f} s")
    path = predict_path(model, meas_window)
    if len(hs) == 1:
        return path[0]
    return np.array([np.interp(lead_s, hs, path[:, k]) for k in range(3)])


def save_checkpoint(path, model, **meta):
    """Save weights plus the settings needed to rebuild and use the model. meta: anything extra to record."""
    v2 = len(model.steps) > 1
    ck = {"state_dict": model.state_dict(), "hidden": model.gru.hidden_size, "layers": model.gru.num_layers,
          "window": model.window, "dt": DT, "format": 2 if v2 else 1,
          "horizon_steps": list(model.steps), "out_scales_m": [float(s) for s in model.scales],
          "features": {"rel_scale_m": REL_SCALE, "abs_scale_m": ABS_SCALE, "in_dim": IN_DIM}}
    if not v2:
        ck.update(lead_s=round(model.steps[0] * DT, 6), lead_steps=model.steps[0])
    ck.update(meta)
    torch.save(ck, path)


def load_model(path):
    """Load a checkpoint written by save_checkpoint (v1 or v2). Returns (model in eval mode, metadata dict).
    meta always has "window", "horizons_s" and "format" (1 or 2)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if abs(ck["dt"] - DT) > 1e-9:
        raise ValueError(f"{path}: trained with dt={ck['dt']}; code expects dt={DT}")
    if "horizon_steps" in ck:
        steps, scales = ck["horizon_steps"], ck["out_scales_m"]
    else:                                     # v1 checkpoint (before the multi-horizon model)
        steps, scales = [ck["lead_steps"]], [OUT_SCALE]
    model = AircraftGRU(hidden=ck["hidden"], layers=ck["layers"], window=ck["window"], steps=steps, scales=scales)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ck.setdefault("format", 1)
    ck["horizons_s"] = [round(s * DT, 6) for s in steps]
    return model, ck


def model_info(path):
    """Checkpoint settings without building the model: dict(kind, format, window, horizons_s, lead_s, steer_lead_s).
    kind "single-lead" (old v1: steer_lead_s = its own lead) or "path" (v2: steer_lead_s = LEAD_S, any 0-H s works)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    steps = ck.get("horizon_steps", [ck.get("lead_steps")])
    hs = [round(s * ck["dt"], 6) for s in steps]
    single = len(hs) == 1
    return {"kind": "single-lead" if single else "path", "format": 1 if single else 2, "window": ck["window"],
            "horizons_s": hs, "lead_s": hs[0] if single else None, "steer_lead_s": hs[0] if single else LEAD_S}


def main(argv=None):
    """python3 -m predictors.ai_model --lead MODEL.pt               -> steering lead for this model (old: its own 0.3 s)
       python3 -m predictors.ai_model --lead --want 0.1 MODEL.pt    -> 0.1 if the model can do it (new path model),
                                                                       else the old model's own lead (0.3)
       python3 -m predictors.ai_model MODEL.pt                      -> the model settings"""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--lead", action="store_true", help="print only the steering lead (s): old model = its own lead")
    ap.add_argument("--want", type=float, default=None, help="with --lead: the lead you would like (s)")
    a = ap.parse_args(argv)
    info = model_info(a.model)
    if a.lead:
        lead = info["steer_lead_s"]
        if a.want is not None and info["kind"] == "path" and 0.0 <= a.want <= info["horizons_s"][-1]:
            lead = a.want
        print(f"{lead:g}")
    else:
        print(info)


if __name__ == "__main__":
    main()
