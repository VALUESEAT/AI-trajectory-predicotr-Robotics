"""ROS-free tests: python -m pytest Robotics/ros2_ws/src/predictors/test -q"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))                      # predictors package
sys.path.insert(0, str(HERE.parents[1] / "training"))         # train_ai_predictor
from predictors import ai_model as am
import train_ai_predictor as tr


def test_features_newest_is_zero_relative():
    m = np.cumsum(np.ones((am.WINDOW, 3)) * 10.0, axis=0)
    f = am.features(m)
    assert f.shape == (am.WINDOW, am.IN_DIM)
    assert np.allclose(f[-1, :3], 0.0)
    assert np.isfinite(f).all()


def test_predict_position_is_near_last_measurement_for_untrained_model():
    torch.manual_seed(0)
    model = am.AircraftGRU()                      # v1 layout: one lead
    m = np.linspace([0, 0, 1000], [100, 0, 1000], am.WINDOW)
    p = am.predict_position(model, m)
    assert p.shape == (3,) and np.isfinite(p).all()
    assert np.linalg.norm(p - m[-1]) < 50 * am.OUT_SCALE


def v2_model(hidden=8):
    steps = list(range(1, am.H_STEPS + 1))
    return am.AircraftGRU(hidden=hidden, layers=1, window=am.WINDOW, steps=steps, scales=am.out_scales(steps))


def test_v2_path_shape_and_interpolation():
    torch.manual_seed(0)
    model = v2_model()
    m = np.linspace([5000, 0, 1000], [5300, 0, 1000], am.WINDOW + 5)   # longer than the window: the tail is used
    path = am.predict_path(model, m)
    assert path.shape == (am.H_STEPS, 3) and np.isfinite(path).all()
    hs = am.model_horizons_s(model)
    assert np.isclose(hs[0], 0.1) and np.isclose(hs[-1], am.H_MAX)
    assert np.allclose(am.predict_position(model, m, 0.3), path[2], atol=1e-6)
    assert np.allclose(am.predict_position(model, m, 0.25), (path[1] + path[2]) / 2, atol=1e-6)
    assert np.allclose(am.predict_position(model, m), path[2], atol=1e-6)      # default lead = LEAD_S
    with pytest.raises(ValueError):
        am.predict_position(model, m, 6.0)
    with pytest.raises(ValueError):
        am.predict_path(model, m[:5])                                         # window not full


def test_v2_checkpoint_round_trip(tmp_path):
    torch.manual_seed(2)
    model = v2_model()
    path = tmp_path / "v2.pt"
    am.save_checkpoint(path, model, noise_sigma=10.0)
    loaded, meta = am.load_model(path)
    m = np.linspace([3000, 1000, 1500], [3200, 1100, 1500], am.WINDOW)
    assert np.allclose(am.predict_path(model, m), am.predict_path(loaded, m), atol=1e-4)
    assert meta["format"] == 2 and meta["window"] == am.WINDOW and len(meta["horizons_s"]) == am.H_STEPS
    assert np.allclose(meta["out_scales_m"], am.out_scales(range(1, am.H_STEPS + 1)))


def test_v1_checkpoint_without_new_keys_still_loads(tmp_path):
    # the layout of the old ~/ai_predictor.pt (written before the multi-horizon model): no format/horizon keys
    torch.manual_seed(3)
    model = am.AircraftGRU(hidden=8, layers=2, window=am.V1_WINDOW)
    path = tmp_path / "old.pt"
    torch.save({"state_dict": model.state_dict(), "hidden": 8, "layers": 2, "window": 20, "dt": 0.1,
                "lead_s": 0.3, "lead_steps": 3, "val_rmse_m": 9.2}, path)
    loaded, meta = am.load_model(path)
    assert meta["format"] == 1 and loaded.window == 20 and np.allclose(meta["horizons_s"], [0.3])
    m = np.linspace([0, 0, 1000], [100, 50, 1000], 20)
    assert np.allclose(am.predict_position(model, m), am.predict_position(loaded, m), atol=1e-5)
    assert am.predict_path(loaded, m).shape == (1, 3)
    with pytest.raises(ValueError):
        am.predict_position(loaded, m, 1.0)                                   # v1: only its own lead


@pytest.mark.skipif(not os.path.exists(os.path.expanduser("~/ai_predictor.pt")), reason="no ~/ai_predictor.pt")
def test_real_old_model_loads():
    model, meta = am.load_model(os.path.expanduser("~/ai_predictor.pt"))
    m = np.linspace([5000, 0, 3000], [5190, 20, 3000], model.window)
    p = am.predict_position(model, m)
    assert np.linalg.norm(p - (m[-1] + (m[-1] - m[-2]) * 3)) < 30      # about 0.3 s further along the line


def test_make_index_respects_flight_boundaries():
    f1 = np.zeros((40, 3)); f2 = np.zeros((30, 3))
    P, g = tr.make_index([f1, f2], am.LEAD_STEPS)
    assert P.shape == (70, 3)
    assert g.min() == am.WINDOW - 1
    # target index g+LEAD_STEPS must stay inside the same flight
    assert all(gi + am.LEAD_STEPS <= 39 or 40 <= gi <= 69 for gi in g)
    assert not any(gi + am.LEAD_STEPS in range(40, 40 + am.WINDOW - 1) for gi in g if gi < 40)


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(1)
    model = am.AircraftGRU(hidden=8, layers=1, window=am.V1_WINDOW)
    path = tmp_path / "m.pt"
    am.save_checkpoint(path, model, noise_sigma=10.0)
    loaded, meta = am.load_model(path)
    m = np.linspace([0, 0, 1000], [100, 50, 1000], am.V1_WINDOW)
    assert np.allclose(am.predict_position(model, m), am.predict_position(loaded, m), atol=1e-5)
    assert meta["lead_s"] == am.LEAD_S and meta["format"] == 1


def test_training_smoke(tmp_path):
    # three synthetic straight flights; check the whole training path runs and writes a checkpoint
    d = tmp_path / "flights"; d.mkdir()
    for k in range(3):
        t = np.arange(300) * 0.1
        pos = np.stack([1000 + 100 * t, 2000 + k * 50 + 0 * t, 3000 + 0 * t], axis=1)
        with open(d / f"traj_straight_{k:02d}.csv", "w") as fh:
            fh.write("t,x,y,z,vx,vy,vz\n")
            for i in range(300):
                fh.write(f"{t[i]:.1f},{pos[i,0]:.3f},{pos[i,1]:.3f},{pos[i,2]:.3f},100,0,0\n")
    out = tmp_path / "m.pt"
    for lead_s, window in ((0.3, 20), (None, am.WINDOW)):              # v1 and v2
        args = tr.argparse.Namespace(train=str(d), test=str(d), out=str(out), epochs=1, patience=1, batch=64,
                                     lr=1e-3, hidden=8, layers=1, sigma=10.0, seed=0, lead_s=lead_s, sigma_range=None,
                                     window=window, horizon_max=2.0, short_s=0.5, short_weight=3.0, lr_patience=2,
                                     max_minutes=0, samples_per_epoch=0, threads=2, cpu=True, save_best=True,
                                     copy_to=str(tmp_path / "copy.pt"))
        test = tr.train(args)
        assert out.exists() and np.isfinite(test["ai_rmse_m_s10"])
        model, meta = am.load_model(out)
        assert meta["format"] == (1 if lead_s else 2) and model.window == window
        assert "test" in meta and (tmp_path / "copy.pt").exists()


def test_model_info_and_lead_cli(tmp_path, capsys):
    old, new = tmp_path / "old.pt", tmp_path / "new.pt"
    am.save_checkpoint(old, am.AircraftGRU(hidden=8, layers=1, window=am.V1_WINDOW))
    am.save_checkpoint(new, v2_model())
    assert am.model_info(old) == {"kind": "single-lead", "format": 1, "window": 20, "horizons_s": [0.3],
                                  "lead_s": 0.3, "steer_lead_s": 0.3}
    info = am.model_info(new)
    assert info["kind"] == "path" and info["window"] == am.WINDOW and info["horizons_s"][-1] == am.H_MAX
    for path, want, expect in ((old, None, "0.3"), (old, "0.1", "0.3"), (new, "0.1", "0.1"), (new, None, "0.3")):
        am.main(["--lead", str(path)] + (["--want", want] if want else []))
        assert capsys.readouterr().out.strip() == expect
