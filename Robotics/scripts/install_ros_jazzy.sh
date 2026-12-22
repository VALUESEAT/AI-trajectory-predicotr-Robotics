#!/usr/bin/env bash
# Installs ROS 2 Jazzy + Gazebo (Harmonic) + ros2_control. Needs sudo and Ubuntu 24.04 (noble) -
# Jazzy is NOT available for newer Ubuntu releases (check: lsb_release -a).
#   bash Robotics/scripts/install_ros_jazzy.sh
set -e
. /etc/os-release
if [ "$VERSION_ID" != "24.04" ]; then
  echo "This needs Ubuntu 24.04, you have $VERSION_ID. In Windows PowerShell: wsl --install -d Ubuntu-24.04"; exit 1
fi
sudo apt update && sudo apt install -y software-properties-common curl
sudo add-apt-repository -y universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $UBUNTU_CODENAME main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
sudo apt update
sudo apt install -y ros-jazzy-desktop ros-dev-tools ros-jazzy-ros-gz ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-control ros-jazzy-ros2-controllers ros-jazzy-xacro ros-jazzy-joint-state-publisher-gui
grep -q "/opt/ros/jazzy/setup.bash" ~/.bashrc || echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
echo "Done. Open a new terminal, then: bash Robotics/scripts/smoke_test.sh"
