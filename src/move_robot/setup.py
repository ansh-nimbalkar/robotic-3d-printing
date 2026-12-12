from setuptools import find_packages, setup
import os
from glob import glob

package_name = "move_robot"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "gcode"), glob("gcode/*.gcode")),
        (
            os.path.join("share", package_name, "config"),
            glob("config/*.yaml") + glob("config/*.xacro"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Abdul Shahzeb",
    maintainer_email="z5311131@ad.unsw.edu.au.com",
    description="UR16e AtomSlicer trajectory execution and micro-ROS extrusion",
    license="OpenSSL",
    entry_points={
        "console_scripts": [
            "move_ur = move_robot.move_ur:main",
            "atomslicer_trajectory = move_robot.atomslicer_trajectory:main",
            "calibrate_extruder = move_robot.calibrate_extruder:main",
            "atomslicer_extruder = move_robot.atomslicer_extruder:main",
            "print_recorder = move_robot.print_recorder:main",
        ],
    },
)
