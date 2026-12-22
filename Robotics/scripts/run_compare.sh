#!/usr/bin/env bash
# AI and Kalman at the same time, on the same flight and the same noisy radar points (Acts 2 and 3).
# Opens Gazebo, RViz (with the crosshair panel), the "Compare view (AI vs Kalman)" and the "Trails view" windows.
#   bash Robotics/scripts/run_compare.sh [flight] [ai|kalman] [launch options]
#     flight: turn_001, extreme_001, near_001 ... or manual (fly it yourself with the "Aircraft control" panel)
#     second word: which predictor drives the head (default ai); the other runs alongside, the scores are the same
#   bash Robotics/scripts/run_compare.sh extreme_001             # Act 2
#   bash Robotics/scripts/run_compare.sh manual                  # Act 3
#   bash Robotics/scripts/run_compare.sh turn_001 ai show_rviz:=false     # lighter
# MODEL=<path.pt> for another model (default: the extreme model). Ctrl+C stops everything this demo started.
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FLIGHT="${1:-turn_001}"; DRIVE="${2:-ai}"
MODEL="${MODEL:-$ROOT/models/extreme_model/ai_predictor_extreme.pt}"
case "$DRIVE" in ai|kalman) ;; *) echo "second word must be ai or kalman (got: $DRIVE)"; exit 1;; esac
if [ "$FLIGHT" = manual ]; then FILE=manual
else
  FILE="$ROOT/Robotics/flights/trajectories/test/traj_${FLIGHT}.csv"
  [ -f "$FILE" ] || { echo "flight not found: $FILE"; exit 1; }
fi
[ -f "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }
[ -f "$ROOT/Robotics/ros2_ws/install/setup.bash" ] || { echo "not built yet: run  bash setup.sh"; exit 1; }

source /opt/ros/jazzy/setup.bash
source "$ROOT/Robotics/ros2_ws/install/setup.bash"
source "$HERE/safe_launch.sh"
check_nothing_running

echo "flight: $FILE"
echo "head driven by: $DRIVE   (the other predictor runs alongside)"
shift 2 2>/dev/null || shift $# 2>/dev/null
STEER_LEAD="$(cd "$ROOT/Robotics/ros2_ws/src/predictors" && python3 -m predictors.ai_model --lead --want 0.1 "$MODEL" 2>/dev/null || echo 0.3)"
echo "steering lead: $STEER_LEAD s"
safe_launch "$ROOT/logs/compare_run.log" "NOW|COMPARE|ERROR|Traceback" predictors compare_demo.launch.py \
  flight_file:="$FILE" model_path:="$MODEL" steer_lead_s:="$STEER_LEAD" drive:="$DRIVE" "$@"
