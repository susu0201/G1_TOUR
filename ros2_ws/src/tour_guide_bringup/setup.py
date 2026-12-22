from glob import glob
import os
from setuptools import find_packages, setup

package_name = "tour_guide_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="zzh",
    maintainer_email="zzh@lab.local",
    description="Bringup launch files for agibot_x2_tour_guide",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "x2_imu_preprocessor_node = tour_guide_bringup.x2_imu_preprocessor_node:main",
            "prior_reloc_node = tour_guide_bringup.prior_reloc_node:main",
            "nav2_map_export = tour_guide_bringup.nav2_map_export:main",
        ],
    },
)
