from setuptools import setup

package_name = 'sprint1_demo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/sprint1.launch.py']),
        ('share/' + package_name + '/worlds', ['worlds/sprint1_world.sdf']),
        ('share/' + package_name + '/rviz', ['rviz/sprint1.rviz']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'gz_aircraft_relay = sprint1_demo.gz_aircraft_relay:main',
            'demo_tracker = sprint1_demo.demo_tracker:main',
        ],
    },
)
