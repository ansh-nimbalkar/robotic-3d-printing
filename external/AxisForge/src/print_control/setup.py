from setuptools import find_packages, setup

package_name = "print_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(include=[package_name, package_name + ".*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Abdul Shahzeb",
    maintainer_email="z5311131@ad.unsw.edu.au",
    description="AxisForge keyboard bed probe and its motion-planning dependencies.",
    license="OpenSSL",
    entry_points={
        "console_scripts": [
            "bed_probe = print_control.bed_probe:main",
        ],
    },
)
