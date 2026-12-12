# UR16e non-planar 3D printing

Print an STL using AtomSlicer, ROS 2 Humble and a Portenta H7 extruder:

```text
STL → AtomSlicer G-code + normals → TCP poses → calibrated joint trajectory
    → move_ur → UR16e controller → execution progress → extrusion follower → Portenta
```

The workflow below works with user-supplied STLs that fit the bed, robot workspace
and tool clearance. Run commands from the repository root. Use the same job folder
throughout, and choose a new folder for each model or slicing revision.

## 1. Build and setup

Requires Ubuntu 22.04, ROS 2 Humble, the official UR driver and `micro_ros_agent`.

```bash
source /opt/ros/humble/setup.bash
sudo apt install build-essential cmake python3-pip python3-colcon-common-extensions \
  ros-humble-ur-robot-driver ros-humble-ur-controllers ros-humble-rviz2
python3 -m pip install -r requirements.txt
bash tools/build_workspace.sh
cmake -S external/AtomSlicer -B external/AtomSlicer/build
cmake --build external/AtomSlicer/build --parallel 4
```

Source `tools/lab_env.bash` in each terminal. It also sources the agent installation
at `~/micro_ros_agent_ws/install/local_setup.bash` when present.

Settings are in `src/move_robot/config/ur16e_print.yaml`:

| Setting | Working setup |
| --- | --- |
| Robot IP / real ROS domain | `192.168.0.100` / `91` |
| Bed | 235 × 235 mm |
| Tool0-to-tip offset | `[-65.73, 3.56, 99.38]` mm |
| Extrusion | `221.43` steps/mm, scale `1.0`; remeasure after hardware changes |
| Portenta / DRV8825 | USB serial, DIR pin 13, STEP pin 14 |

Flash `Arduino/DRV8825_microros/DRV8825_microros.ino` to the Portenta H7 M7 using
`micro_ros_arduino` for Humble and AccelStepper. Firmware uses domain 91 and a
300 ms command-loss watchdog. ENABLE and microstep wiring are configured physically.
Control nozzle/bed temperature externally; G-code heating, homing and fan commands
are not executed. The driver, planner and probe must use the same robot calibration.

## 2. Generate the AtomSlicer path

Prepare an STL in millimetres, sized and oriented for printing. Set your input
path and job folder:

```bash
STL_FILE="/absolute/path/to/your_model.stl"
JOB_DIR="$PWD/generated/my_model"
mkdir -p "$JOB_DIR"

external/AtomSlicer/build/slicer "$STL_FILE" \
  -d 0.6 -h 0.5 -t 30 -b 2 -i 4 -o 1 \
  -3 "$JOB_DIR/model.gcode" -p "$JOB_DIR/model.ply"
```

For the included example, set `STL_FILE="$PWD/STL/Hemisphere.stl"`.

- `-d`: nozzle diameter; `-h`: layer-height/nozzle-diameter ratio.
- `-t` / `-b`: maximum top/bottom tilt in degrees.
- `-i`: infill, 0 full / 1 hollow / 2 grid / 3 cubic / 4 gyroid.
- `-o 1`: conformal top/bottom orientation; `-o 0`: smoothly conformal orientation.

Adjust these example settings for your model and nozzle. **Use `-3`**: its normal
comments provide the robot's non-planar orientations. Keep those comments intact.

## 3. Generate the model's print frame

Use the saved bed contacts only if the bed/tool setup is unchanged. Otherwise,
[probe again](#bed-probing) and select the new contacts as `--input`.

```bash
source tools/lab_env.bash
JOB_DIR="$PWD/generated/my_model"
python3 -B tools/axisforge_bed_to_print_frame.py \
  --input calibration/bed_contacts.yaml \
  --calibration-file src/move_robot/config/ur16e_calibration.yaml \
  --gcode "$JOB_DIR/model.gcode" --output "$JOB_DIR/print_frame.yaml" --approve
```

`--approve` confirms the contacts belong to the current physical setup. The frame
centres the model on the measured bed and includes its first-layer height—do not
add that height again. Regenerate the frame and plan after changing G-code.

## 4. Preview and simulate

In a new terminal, set `JOB_DIR` to the folder created above:

```bash
source tools/lab_env.bash
export ROS_DOMAIN_ID=189 ROS_LOCALHOST_ONLY=1
JOB_DIR="$PWD/generated/my_model"
ros2 launch move_robot ur16e_print.launch.py \
  mode:=fake execute:=false extrude:=false rviz:=true \
  config:="$PWD/src/move_robot/config/ur16e_print.yaml" \
  gcode_file:="$JOB_DIR/model.gcode" \
  bed_frame_file:="$JOB_DIR/print_frame.yaml" \
  air_print_height_mm:=0 output_dir:="$JOB_DIR/simulation"
```

Inspect the plan, then stop the preview and repeat with `execute:=true` to animate
the fake robot. No hardware is required. In RViz use Fixed Frame `base`, RobotModel
and Marker topics `/atomslicer/path`, `/atomslicer/travel_path`, `/atomslicer/normals`.

If fake execution rejects its start alignment, update
`src/move_robot/config/fake_initial_positions.yaml` to the preview's first target
in radians, rebuild and restart. RViz does not check physical collisions.

## 5. Air-print

Start one driver in a separate terminal. Configure the pendant's External Control
program with the laptop's robot-facing IP and keep that program running:

```bash
source tools/lab_env.bash
export ROS_DOMAIN_ID=91 ROS_LOCALHOST_ONLY=0
ros2 launch move_robot ur16e_robot.launch.py \
  mode:=real publish_frames:=false rviz:=true \
  config:="$PWD/src/move_robot/config/ur16e_print.yaml"
```

Keep this driver running. In another terminal:

```bash
source tools/lab_env.bash
export ROS_DOMAIN_ID=91 ROS_LOCALHOST_ONLY=0
JOB_DIR="$PWD/generated/my_model"
ros2 launch move_robot ur16e_print.launch.py \
  mode:=real execute:=true extrude:=false \
  start_driver:=false start_agent:=false \
  config:="$PWD/src/move_robot/config/ur16e_print.yaml" \
  gcode_file:="$JOB_DIR/model.gcode" \
  bed_frame_file:="$JOB_DIR/print_frame.yaml" \
  air_print_height_mm:=30 output_dir:="$JOB_DIR/air_print"
```

First use `execute:=false` to inspect the real-state plan and approach. Confirm
`scaled_joint_trajectory_controller` is active with `ros2 control list_controllers`.
If start alignment is rejected, reposition under supervision and replan. The
approach is joint interpolation; inspect tool, bed, fixture and hose clearance.

## 6. Print with extrusion

After the air job stops, close its print launch and keep the driver running.
Heat/purge externally, clear previous deposits and check the first-layer gap.
Connect the Portenta to the laptop, then run:

```bash
source tools/lab_env.bash
export ROS_DOMAIN_ID=91 ROS_LOCALHOST_ONLY=0
JOB_DIR="$PWD/generated/my_model"
ros2 launch move_robot ur16e_print.launch.py \
  mode:=real execute:=true extrude:=true \
  start_driver:=false start_agent:=true serial_device:=/dev/ttyACM0 \
  config:="$PWD/src/move_robot/config/ur16e_print.yaml" \
  gcode_file:="$JOB_DIR/model.gcode" \
  bed_frame_file:="$JOB_DIR/print_frame.yaml" \
  air_print_height_mm:=0 output_dir:="$JOB_DIR/material_print"
```

Use the actual serial device. Set `start_agent:=false` if an agent is already
running. The follower handles deposition, travel and prime/retract dwells; do not
publish manual motor commands during printing. Zero extra height offset worked
for the saved hemisphere; check clearance for each setup/model.

## Bed probing

Reprobe after moving the bed or tool. Keep the driver running and stop print
launches. **The probe automatically approaches point 1**: check placement and
clearance in `src/move_robot/config/axisforge_probe.yaml` before starting.

```bash
source tools/lab_env.bash
export ROS_DOMAIN_ID=91 ROS_LOCALHOST_ONLY=0
mkdir -p generated/bed_session
AXISFORGE_KINEMATICS_FILE="$PWD/src/move_robot/config/ur16e_calibration.yaml" \
ros2 run print_control bed_probe \
  --config "$PWD/src/move_robot/config/axisforge_probe.yaml" \
  --output "$PWD/generated/bed_session/bed_contacts.yaml" --paper-mm 0.1
```

Use `w/s` for Z, `i/k` for Y, `j/l` for X, and `1–4` for finer Z steps.
Space records contact; `n/p` lift and change point; `h` lifts; `q` lifts and quits.
Record all nine contacts, then use that output in step 3. The rigid frame does
not compensate bed unevenness.

## Stop, adjust and record

For controlled cancellation, keep the driver and agent alive until `CANCELED`:

```bash
source tools/lab_env.bash
export ROS_DOMAIN_ID=91 ROS_LOCALHOST_ONLY=0
ros2 topic pub --once /ur16e/cancel_atomslicer_trajectory \
  std_msgs/msg/Bool '{data: true}'
```

Use the pendant/lab emergency stop for immediate danger. To run again, restart
the print launch; jobs do not automatically resume.

Adjust `printing.speed_multiplier`, `extrusion_scale` and `steps_per_mm` in the
configuration, then replan. For filament calibration with a stationary arm, heated
nozzle and running agent, use `ros2 run move_robot calibrate_extruder` with no print
follower running.

Each run saves joint trajectories, extrusion schedules and `measurements.jsonl`.
Launch prints the actual directory; existing directories receive a new `run_*`
child. Keep the whole folder together. Summarize a completed recording with:

```bash
python3 -B tools/print_metrics.py /path/to/run/measurements.jsonl
```

## File map

| Path | Purpose |
| --- | --- |
| `src/move_robot/` | Planning, execution, extrusion, configuration and launches |
| `src/atomslicer_bridge/` | G-code normals → TCP poses and RViz markers |
| `external/AtomSlicer/`, `external/AxisForge/` | Slicer and original probe dependencies |
| `Arduino/DRV8825_microros/` | Portenta firmware |
| `calibration/`, `tools/` | Saved bed measurements and preparation/analysis helpers |
| `STL/`, `src/move_robot/gcode/` | Included hemisphere model and working example toolpath |
| `generated/` | Per-model files and recordings; ignored by Git |
