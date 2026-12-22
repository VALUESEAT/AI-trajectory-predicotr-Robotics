#!/usr/bin/env bash
# One predictor driving the Gazebo head (Act 1). Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic. Build first: bash setup.sh
#   bash Robotics/scripts/run_ai_demo.sh [flight] [launch options]
#     flight: turn_001 (default), straight_001, climb_001, waypoint_001, random_001, extreme_001, near_001 ...
#             or manual: fly the aircraft yourself with the "Aircraft control" panel (closing the panel ends the demo)
#     launch options for a slow PC: gui:=false (no Gazebo window), show_rviz:=false, head_view:=false, chase:=false
#   PREDICTOR=kalman bash Robotics/scripts/run_ai_demo.sh turn_001      # Marwa's Kalman filter
#   PREDICTOR=none   bash Robotics/scripts/run_ai_demo.sh turn_001      # no predictor: aims at the raw measurement
#   MODEL=<path.pt>  ...                                                # another model (default: the extreme model)
# Ctrl+C stops everything this demo started (and nothing else). Log: logs/ai_demo_run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FLIGHT="${1:-turn_001}"
MODEL="${MODEL:-$ROOT/models/extreme_model/ai_predictor_extreme.pt}"
PREDICTOR="${PREDICTOR:-ai}"            # ai | kalman | none
case "$PREDICTOR" in ai|kalman|none) ;; *) echo "PREDICTOR must be ai, kalman or none (got: $PREDICTOR)"; exit 1;; esac
if [ "$FLIGHT" = manual ]; then FILE=manual
else
  FILE="$ROOT/Robotics/flights/trajectories/test/traj_${FLIGHT}.csv"
  [ -f "$FILE" ] || { echo "flight not found: $FILE"; exit 1; }
fi
if [ "$PREDICTOR" = ai ]; then [ -f "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }; fi
[ -f "$ROOT/Robotics/ros2_ws/install/setup.bash" ] || { echo "not built yet: run  bash setup.sh"; exit 1; }

source /opt/ros/jazzy/setup.bash
source "$ROOT/Robotics/ros2_ws/install/setup.bash"
source "$HERE/safe_launch.sh"
check_nothing_running

echo "flight: $FILE"
echo "predictor: $PREDICTOR"
[ "$PREDICTOR" = ai ] && echo "model:  $MODEL"
shift 2>/dev/null
# steering lead that fits the model: 0.3 s for the old single-lead model, 0.1 s for the new path model
STEER_LEAD=0.1
if [ "$PREDICTOR" = ai ]; then STEER_LEAD="$(cd "$ROOT/Robotics/ros2_ws/src/predictors" && python3 -m predictors.ai_model --lead --want 0.1 "$MODEL" 2>/dev/null || echo 0.3)"; fi
echo "steering lead: $STEER_LEAD s"
safe_launch "$ROOT/logs/ai_demo_run.log" "NOW|ERROR|Traceback" predictors ai_demo.launch.py \
  flight_file:="$FILE" model_path:="$MODEL" steer_lead_s:="$STEER_LEAD" predictor:="$PREDICTOR" "$@"
