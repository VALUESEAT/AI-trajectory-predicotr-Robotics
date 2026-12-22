#!/usr/bin/env bash
# Shared by run_ai_demo.sh and run_compare.sh (sourced, not run). Starts one `ros2 launch` safely:
#  - refuses to start while another Gazebo / ros2 launch is running (two demos would fight over the same topics),
#    and tells you what is running instead of killing it;
#  - runs the launch in its own session (setsid), so Ctrl+C (or closing the terminal) stops exactly the programs this
#    demo started (Gazebo, RViz, the nodes, the windows) and nothing else on the computer. The whole session is stopped,
#    not only the process group: the Gazebo server moves itself into a group of its own, but stays in the session.

running_demo() {   # lists your own Gazebo / ros2 launch processes, if any
  pgrep -u "$(id -u)" -a -f -- '(^|/)gz sim|ruby .*gz sim|ros2 launch' 2>/dev/null | grep -v -- "pgrep" || true
}

check_nothing_running() {
  local busy
  busy="$(running_demo)"
  if [ -n "$busy" ]; then
    echo "Another Gazebo / ROS launch is already running:"
    echo "$busy" | sed 's/^/   /'
    echo "Stop it first (Ctrl+C in its terminal), then run this again. Nothing was started or stopped."
    exit 1
  fi
}

# safe_launch LOGFILE FILTER ros2-launch-arguments...
safe_launch() {
  local log="$1" filter="$2"; shift 2
  mkdir -p "$(dirname "$log")"
  : > "$log"
  setsid ros2 launch "$@" >"$log" 2>&1 < /dev/null &
  DEMO_PGID=$!                                   # setsid: the launch leads a new process group with this id
  tail -n +1 -f --pid="$DEMO_PGID" "$log" | grep --line-buffered -E "$filter" &
  local tail_pid=$!
  session_alive() { [ -n "$(ps -eo sid= | awk -v s="$DEMO_PGID" '$1==s')" ]; }
  stop_demo() {
    trap - INT TERM HUP
    if session_alive; then
      echo "stopping the demo (only the programs it started) ..."
      kill -INT "$DEMO_PGID" 2>/dev/null           # like Ctrl+C on ros2 launch: it shuts its own programs down
      for _ in $(seq 1 20); do session_alive || break; sleep 0.5; done
      pkill -TERM -s "$DEMO_PGID" 2>/dev/null      # anything of this demo's session still running after 10 s
      for _ in $(seq 1 6); do session_alive || break; sleep 0.5; done
      pkill -KILL -s "$DEMO_PGID" 2>/dev/null
    fi
    kill "$tail_pid" 2>/dev/null
    echo "stopped. Full log: $log"
  }
  trap 'stop_demo; exit 0' INT TERM HUP
  wait "$DEMO_PGID"
  stop_demo
}
