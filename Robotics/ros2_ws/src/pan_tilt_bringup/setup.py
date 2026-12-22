from setuptools import find_packages, setup

package_name = "pan_tilt_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/system.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Abdullah Arif",
    maintainer_email="maintainer@example.com",
    description="Bringup, pointing logger and stand-in nodes for the pan-tilt tracker",
    license="MIT",
    entry_points={
        "console_scripts": [
            "pointing_logger = pan_tilt_bringup.pointing_logger:main",
            "stub_replay = pan_tilt_bringup.stub_replay:main",
            "stub_predictor = pan_tilt_bringup.stub_predictor:main",
            "stub_controller = pan_tilt_bringup.stub_controller:main",
            "stub_robot = pan_tilt_bringup.stub_robot:main",
        ],
    },
)
