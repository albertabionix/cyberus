from setuptools import setup

setup(
    name="cyberus_ros",
    version="0.1.0",
    packages=["cyberus_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/cyberus_ros"]),
        ("share/cyberus_ros", ["package.xml"]),
        ("share/cyberus_ros/launch", ["launch/cyberus.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [
        "controller = cyberus_ros.controller:main",
        "web_teleop = cyberus_ros.web_teleop:main",
    ]},
)
