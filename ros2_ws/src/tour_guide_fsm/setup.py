from setuptools import find_packages, setup

package_name = "tour_guide_fsm"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools", "PyYAML"],
    zip_safe=True,
    maintainer="zzh",
    maintainer_email="zzh@lab.local",
    description="Tour guide fast-loop FSM and behavior tree",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "fsm_node = tour_guide_fsm.fsm_node:main",
            "x2_multimodal_bridge = tour_guide_fsm.x2_multimodal_bridge:main",
        ],
    },
)
