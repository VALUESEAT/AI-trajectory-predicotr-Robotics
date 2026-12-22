#!/usr/bin/env bash
# The final-presentation setup: Gazebo (the head tracking the aircraft) + the "Presentation view" window
# (aircraft flying, the head's trace, live graphs of the predictions against the real path). No RViz, no head view: lighter.
#   bash Robotics/scripts/run_presentation.sh [flight] [ai|kalman|none] [launch options]
#   bash Robotics/scripts/run_presentation.sh turn_001 kalman
#   bash Robotics/scripts/run_presentation.sh turn_001 ai gui:=false        # presentation window only
# Needs the build (bash setup.sh); the AI uses models/extreme_model/ai_predictor_extreme.pt (MODEL=... for another).
# The window needs OpenCV (pip install opencv-python); without it the picture is only saved to ~/demo_shots/presentation_latest.png.
FLIGHT="${1:-turn_001}"; PRED="${2:-ai}"
shift 2 2>/dev/null || shift $# 2>/dev/null
exec env PREDICTOR="$PRED" bash "$(dirname "$0")/run_ai_demo.sh" "$FLIGHT" presentation:=true show_rviz:=false head_view:=false "$@"
