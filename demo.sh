#!/usr/bin/env bash
# The three acts of the final presentation. Build first: bash setup.sh. Ctrl+C ends an act (only its own programs stop).
#   bash demo.sh act1 none     # Act 1a: no predictor, the head aims at the raw radar points   (flight turn_001)
#   bash demo.sh act1 kalman   # Act 1b: Marwa's Kalman filter
#   bash demo.sh act1 ai       # Act 1c: the AI (GRU)
#   bash demo.sh act2          # Act 2: AI and Kalman side by side on a hard flight (extreme_001): Compare + Trails views
#   bash demo.sh act3          # Act 3: you fly the aircraft ("Aircraft control" panel), AI and Kalman are scored live
# Extra launch options go at the end, e.g.  bash demo.sh act2 show_rviz:=false   (lighter)
HERE="$(cd "$(dirname "$0")" && pwd)"
S="$HERE/Robotics/scripts"
act="$1"; shift 2>/dev/null
case "$act" in
  act1) p="${1:-ai}"; shift 2>/dev/null
        case "$p" in none|kalman|ai) ;; *) echo "act1 takes none, kalman or ai"; exit 1;; esac
        exec bash "$S/run_presentation.sh" turn_001 "$p" "$@" ;;
  act2) exec bash "$S/run_compare.sh" extreme_001 ai "$@" ;;
  act3) exec bash "$S/run_compare.sh" manual ai "$@" ;;
  *) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
