# Source this file in a fresh terminal: source tools/lab_env.bash
task_print_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH PYTHONPATH ROS_PACKAGE_PATH
source /opt/ros/humble/setup.bash
if [[ -f "$task_print_root/install/ur16e/local_setup.bash" ]]; then
  source "$task_print_root/install/ur16e/local_setup.bash"
else
  echo 'Build this workspace first: bash tools/build_workspace.sh' >&2
  return 1
fi
# Add only the agent package, not its other build-time underlays.
if [[ -f "$HOME/micro_ros_agent_ws/install/local_setup.bash" ]]; then
  source "$HOME/micro_ros_agent_ws/install/local_setup.bash"
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-91}"
unset task_print_root
