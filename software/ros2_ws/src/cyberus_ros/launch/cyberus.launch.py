from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    arg = LaunchConfiguration
    flag = lambda n: ParameterValue(arg(n), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument("code_dir", default_value="~/cyberus-bringup"),
        DeclareLaunchArgument("dry", default_value="false", description="mock servos and IMU"),
        DeclareLaunchArgument("no_imu", default_value="false", description="real servos, fake level IMU: stand only"),
        DeclareLaunchArgument("gait", default_value="rl", description="rl or open"),
        DeclareLaunchArgument("log_dir", default_value=""),
        DeclareLaunchArgument("port", default_value="8080"),
        # Other computers on the network can't drive the robot over ROS unless this is removed.
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        Node(package="cyberus_ros", executable="controller", output="screen", on_exit=Shutdown(),
             parameters=[{"code_dir": arg("code_dir"), "dry": flag("dry"), "no_imu": flag("no_imu"),
                          "gait": arg("gait"), "log_dir": ParameterValue(arg("log_dir"), value_type=str)}]),
        Node(package="cyberus_ros", executable="web_teleop", output="screen",
             parameters=[{"code_dir": arg("code_dir"),
                          "port": ParameterValue(arg("port"), value_type=int)}]),
    ])
