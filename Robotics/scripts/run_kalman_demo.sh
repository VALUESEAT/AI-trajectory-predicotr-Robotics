#!/usr/bin/env bash
# The Gazebo + RViz pointing demo with Marwa's Kalman filter (no model file needed).
#   bash Robotics/scripts/run_kalman_demo.sh [flight] [launch options]      e.g. turn_001 gui:=false
exec env PREDICTOR=kalman bash "$(dirname "$0")/run_ai_demo.sh" "$@"
