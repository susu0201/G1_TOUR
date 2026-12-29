import os
from glob import glob
from setuptools import find_packages, setup

package_name = "g1_tour_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml") + glob("config/*.xml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="swf",
    maintainer_email="swf@lab18.local",
    description="Unitree G1 EDU tour guide ROS 2 bridge",
    license="MIT",
    entry_points={
        "console_scripts": [
            "g1_as2_localizer = g1_tour_bridge.as2_localizer_node:main",
            "g1_cmd_vel_bridge = g1_tour_bridge.cmd_vel_bridge_node:main",
            "g1_tour_bridge = g1_tour_bridge.tour_bridge_node:main",
            "g1_sensor_bridge = g1_tour_bridge.g1_sensor_bridge_node:main",
        ],
    },
)
