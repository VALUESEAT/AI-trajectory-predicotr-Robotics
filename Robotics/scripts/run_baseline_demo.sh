#!/usr/bin/env bash
# The same demo with NO predictor: the head aims at the raw noisy measurement (the baseline to compare with).
#   bash Robotics/scripts/run_baseline_demo.sh [flight] [launch options]
exec env PREDICTOR=none bash "$(dirname "$0")/run_ai_demo.sh" "$@"
