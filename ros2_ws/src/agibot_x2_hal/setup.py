from setuptools import find_packages, setup

package_name = "agibot_x2_hal"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="zzh",
    maintainer_email="zzh@lab.local",
    description="Hardware Abstraction Layer for AgiBot Lingxi X2",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "x2_nav2_cmd_vel_bridge = agibot_x2_hal.nav2_cmd_vel_bridge:main",
        ],
    },
)
