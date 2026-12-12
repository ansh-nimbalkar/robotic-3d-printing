#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Avoid capturing unrelated source overlays or the old workspace installation.
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH PYTHONPATH ROS_PACKAGE_PATH
set +u
source /opt/ros/humble/setup.bash
set -u
cd "$task_root"
colcon --log-base log/ur16e build --build-base build/ur16e --install-base install/ur16e \
  --packages-select move_robot atomslicer_bridge print_control extrusion_control \
  --cmake-args -DBUILD_TESTING=OFF \
  --event-handlers console_direct+
