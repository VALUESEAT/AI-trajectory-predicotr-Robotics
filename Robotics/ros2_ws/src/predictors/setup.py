from setuptools import find_packages, setup

package_name = "predictors"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/ai_demo.launch.py", "launch/compare_demo.launch.py"]),
        ("share/" + package_name + "/rviz", ["rviz/ai_demo.rviz"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Jasim Aboulabdeh",
    description="Trajectory predictors: AI (GRU) predictor node; Kalman predictor lives here too (Marwa)",
    license="MIT",
    entry_points={
        "console_scripts": [
            "ai_predictor = predictors.ai_predictor_node:main",
            "kalman_predictor = predictors.kalman_predictor_node:main",
            "predictive_tracker = predictors.demo_pointing:main_tracker",
            "demo_readout = predictors.demo_pointing:main_readout",
            "chase_camera = predictors.chase_camera:main",
            "scene_labels = predictors.scene_labels:main",
            "scope_view = predictors.scope_view:main",
            "smooth_aircraft_relay = predictors.smooth_aircraft_relay:main",
            "aircraft_control = predictors.aircraft_control:main",
            "live_plot = predictors.live_plot:main",
            "presentation_view = predictors.presentation_view:main",
            "trails_view = predictors.trails_view:main",
            "compare_view = predictors.compare_view:main",
        ],
    },
)
