#!/usr/bin/env bash
# One-time setup: checks what is installed, builds the ROS 2 packages, runs the tests. Installs nothing by itself.
#   bash setup.sh            # check + build + tests
#   bash setup.sh --no-tests # check + build only
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
ok=1
echo "== checking"
if [ -r /etc/os-release ]; then . /etc/os-release; [ "$VERSION_ID" = "24.04" ] || echo "  note: made for Ubuntu 24.04, this is $PRETTY_NAME"; fi
if [ ! -f /opt/ros/jazzy/setup.bash ]; then
  echo "  MISSING: ROS 2 Jazzy + Gazebo Harmonic. Install with: bash Robotics/scripts/install_ros_jazzy.sh (needs sudo)"; ok=0
fi
command -v colcon >/dev/null || { echo "  MISSING: colcon (installed by install_ros_jazzy.sh: ros-dev-tools)"; ok=0; }
missing=$(python3 - <<'PY'
import importlib.util
need = {"torch": "torch", "numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "cv2": "opencv-python", "pytest": "pytest"}
print(" ".join(p for m, p in need.items() if importlib.util.find_spec(m) is None))
PY
)
if [ -n "$missing" ]; then
  echo "  MISSING Python packages: $missing"
  echo "    install: pip install $missing   (CPU torch is enough: pip install torch --index-url https://download.pytorch.org/whl/cpu)"
  ok=0
fi
[ "$ok" = 1 ] || { echo "Fix the items above, then run bash setup.sh again."; exit 1; }
echo "  ROS 2 Jazzy, colcon and the Python packages are there"

echo "== building (Robotics/ros2_ws)"
source /opt/ros/jazzy/setup.bash
cd "$ROOT/Robotics/ros2_ws"
colcon build --base-paths src ../pan_tilt_description ../sprint1_demo 2>&1 | tail -n 3
cd "$ROOT"

if [ "$1" != "--no-tests" ]; then
  echo "== tests (no ROS needed, about a minute)"
  python3 -m pytest -q -p no:cacheprovider Robotics/ros2_ws/src/predictors/test Robotics/ros2_ws/src/pan_tilt_bringup/test \
    Robotics/flights/tests Robotics/sprint1_demo/test 2>&1 | tail -n 3
fi
echo "== done. Run a demo with:  bash demo.sh act2   (see README.md)"
