Reference source: AxisForge-main.zip supplied for this project.

Archive SHA-256: fd9bf18107e82627d417a8ae5d88f45999171ea06401d9d100f9fc8d78a836a8

The bed_probe.py keyboard and motion workflow is preserved. Its output additionally identifies dry-run captures and the calibration checksum, creates the output directory, and checks directory writes before constructing robot command interfaces. motion_planner.py uses the thesis calibrated UR16e model and tighter numerical IK convergence; geometric tolerances are unchanged. Only the bed-probe entrypoint and its imported helpers are retained; robot printing
is owned by move_ur. The probe configuration defaults to move_robot/config/axisforge_probe.yaml.
