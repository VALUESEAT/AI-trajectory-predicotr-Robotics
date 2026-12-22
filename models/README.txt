GRU model weights - AI trajectory predictor (Jasim, AIE401 Sprint 2)

All files are PyTorch checkpoints written by train_ai_predictor.py. Each one stores the BEST epoch
of its run (lowest validation error), not the last epoch. Load with predictors/ai_model.py load_model().
Every model: 2-layer GRU, input = last 20 measurements (2 s at 10 Hz), 10 m training noise unless noted.

main_model/
  ai_predictor.pt          The first model (Sprint 2). Colab T4 run, predicts 0.3 s ahead.
                           21 epochs (early stop), best epoch 16, validation 9.20 m.
                           Test (100 flights): AI 9.30 m vs 48.1 m no predictor, 28.5 m straight line.
                           Put it at ~/ai_predictor.pt on the robot PC.

horizon_study/             same model, trained 15 epochs each for different look-ahead times
  ai_lead0.3.pt            0.3 s ahead: best epoch 14, validation 9.17 m, test 9.26 m (0.038 deg)
  ai_lead1.0.pt            1.0 s ahead: best epoch 15, validation 14.71 m (0.060 deg)
  ai_lead2.0.pt            2.0 s ahead: best epoch 15, validation 26.57 m, test 26.13 m (0.104 deg)

improvement_experiments/   attempts to beat the base model (none clearly did)
  A_base_L0.3.pt / A_base_L2.0.pt       base model (same as horizon_study 0.3 s and 2.0 s)
  B_mix_L0.3.pt  / B_mix_L2.0.pt        trained with mixed noise levels: validation 9.38 m / 28.01 m
  C_mixbig_L0.3.pt / C_mixbig_L2.0.pt   mixed noise + bigger model (128 hidden): validation 9.48 m / 27.88 m

extreme_model/             added 20 Dec 2026, trained on Colab (see Robotics_AI_predictor\ai_predictor_extreme\README.txt)
  ai_predictor_extreme.pt  THE MODEL USED IN THE DEMO. 3 s window, predicts the path 0.1-5 s ahead, trained on normal + extreme + near flights.
                           Best epoch 7 of 13. At 0.3 s: normal 8.8 m (Kalman 8.2), extreme 17.7 m (Kalman 47.1),
                           near 11.8 m (Kalman 21.2).
  horizon_table_extreme.md all results
