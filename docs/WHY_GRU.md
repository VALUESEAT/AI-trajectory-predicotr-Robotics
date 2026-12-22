# Why a GRU? Its gates, and how it differs from the Kalman filter

## 1. The problem

The radar gives a noisy aircraft position (about 10 m off on each axis) every 0.1 s. The pan-tilt head must point at
where the aircraft **will** be, not where it was. So the predictor gets a **sequence** of noisy points, ordered in
time, and must answer: where will the aircraft be 0.1 s, 0.5 s, 1 s … 5 s from now?

Two kinds of method can do that:
- **Model-based (the Kalman filter):** write down the physics ("the aircraft keeps its velocity") and let the
  filter estimate position and velocity from the noisy points.
- **Learned (the GRU):** show a neural network thousands of example flights and let it learn how aircraft really move,
  including turns, climbs and dives.

## 2. Why a recurrent network, and why the GRU

| need | why it points to a GRU |
|---|---|
| The input is a time series; order matters | A recurrent network (RNN) reads the points one by one and keeps a *memory* (hidden state) of the motion so far. Every time step uses the same weights, which suits a sequence. |
| It must see *change*: speed, turn rate, climb rate | The memory carries "how the motion is changing" from step to step. That is how it detects a bend in the track. |
| A plain RNN forgets and trains badly | Gated RNNs (GRU, LSTM) fix the vanishing-gradient problem: the gates decide what to keep, so useful information survives and training is stable. |
| GRU vs LSTM | A GRU has **2 gates and one state**; an LSTM has 3 gates plus a separate cell state. With the same size the GRU has about 25% fewer parameters, trains faster and is usually as accurate on short sequences. Ours is only 30 steps (3 s). |
| GRU vs Transformer | A Transformer needs much more data and computation. It is designed for long sequences, and ours is 30 points. The GRU runs live at 10 Hz on a laptop CPU in a few milliseconds. |
| GRU vs a plain feed-forward network (MLP) | An MLP on the 30 flattened points could also work, but it doesn't know that the points are ordered in time. The GRU's step-by-step memory matches the physics of a moving object. |

## 3. The GRU's gates

At each time step t the GRU gets the input x_t (one radar point, as 6 numbers) and its previous memory h_(t−1)
(128 numbers). It produces the new memory h_t. These are the equations PyTorch uses (σ = sigmoid, which gives 0…1;
⊙ = element-wise product):

```
r_t = σ( W_ir x_t + b_ir + W_hr h_(t−1) + b_hr )               reset gate
z_t = σ( W_iz x_t + b_iz + W_hz h_(t−1) + b_hz )               update gate
n_t = tanh( W_in x_t + b_in + r_t ⊙ (W_hn h_(t−1) + b_hn) )    candidate memory
h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_(t−1)                          new memory
```

- **Update gate z** (how much old memory to *keep*). Each of the 128 memory cells has its own z between 0 and 1.
  Near 1 it keeps the old value. This is how the network averages over many radar points and filters out the noise
  on a steady straight line. Near 0 it replaces the value with the new candidate, which it does when something changes.
- **Reset gate r** (how much of the past to use when forming the *new* candidate). Near 0 the candidate is built
  almost only from the new radar point and ignores the old memory. This lets the network "start fresh" when the
  aircraft starts a turn, so the old straight-line motion doesn't dominate.
- **Candidate n** (the proposed new memory). It is built with tanh, which together with the sigmoid gates makes the
  GRU **nonlinear**. That is what lets it represent curved motion.

Both gates are **learned**: their weights W and biases b were trained on 2,000 flights. Nobody told the network what
a turn is. It learned when to keep and when to reset from the examples.

### Our network

```
30 radar points (3 s) → features (6 per point) → GRU layer 1 (128) → GRU layer 2 (128) → last memory h_30
                                                              → Linear 128 → 150 = 50 horizons × (x, y, z)
```

- **Features** (`ai_model.py`): each point relative to the newest point ÷ 100 m (the shape of the motion), plus the
  newest absolute position ÷ 10 km (where the aircraft is).
- **Output:** the displacement from the newest point to the position 0.1, 0.2, … 5.0 s ahead. Row h is scaled by
  (30 + 250·h) m so that every horizon has numbers of similar size.
- **Parameters:** 170,646 in total.
  - GRU layer 1: 3 × (128·6 + 128·128 + 2·128) = 52,224
  - GRU layer 2: 3 × (2·128·128 + 2·128) = 99,072
  - Linear output layer: 128·150 + 150 = 19,350
- **Training:** 2,000 simulated flights (normal, extreme, near), 10 m noise added on the fly, mean squared error with
  the first 0.5 s weighted 3×, Adam, early stopping (best epoch 7 of 13), on a Colab T4 GPU.

## 4. GRU vs Kalman filter

| | Kalman filter (Marwa) | GRU (Jasim) |
|---|---|---|
| where its knowledge comes from | physics written by hand: constant velocity | learned from 2,000 example flights |
| motion model | **linear**: `x_next = F · x`, F fixed | **nonlinear**: sigmoid/tanh gates, any shape it learned |
| state / memory | position + velocity (6 numbers) and its uncertainty P | 2 × 128 hidden numbers, no stated meaning |
| how much history | all of it (recursive average) | the last 3 s (30 points) |
| treats a turn as | random noise around zero acceleration, so it lags and overshoots | a pattern it recognises and continues |
| knows its own uncertainty | yes (covariance P) | no |
| tuning | 2 numbers (radar noise 10 m, `ACCEL_NOISE` 20) | 170,646 weights, trained |
| data needed | none | thousands of flights |
| best case | **optimal** for straight, constant-speed flight | manoeuvring flight, which it has seen in training |
| weak spot | turns, climbs, dives (nonlinear motion) | motion unlike its training data; it can't explain itself |
| predicts how far ahead | any time t (position + velocity × t) | 50 fixed horizons, 0.1–5 s |
| cost | a few small matrix operations | a few milliseconds on a CPU |

**In one sentence:** the Kalman filter *assumes* the aircraft flies straight and is the best possible estimator when
that is true. The GRU *learned* how aircraft actually fly, so it is slightly worse on a perfectly straight line but
much better as soon as the aircraft turns. See `docs/STRAIGHT_VS_EXTREME.md` for the screenshots and numbers.

### What both share

- The same input (the same noisy radar points, live, on `/aircraft/measured`) and the same kind of output
  (`/aircraft/predicted` plus a predicted path).
- The same head controller steers with either one, so the demo can swap them and compare them fairly.

### Why not just average them?

We tested it (`score_predictors.py`, the "AI + Kalman average" row). On straight flights the average is between the
two. On extreme flights it is clearly worse than the AI alone (29.3 m vs 17.9 m), because Kalman's turn error is
systematic (always to the outside of the curve), so averaging doesn't cancel it. A smarter mix, for example switching
to the AI when a turn is detected, would be future work.
