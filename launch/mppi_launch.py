import os

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    mppi_params = os.path.join(
        get_package_share_directory('mppi_controller'),
        'config', 'mppi_params.yaml')

    mppi_controller = Node(
        package='mppi_controller',
        executable='controller_node.py',
        name='mppi_controller',
        output='screen',
        remappings=[
            ('/cmd_vel', '/husky_velocity_controller/cmd_vel_unstamped'),
            ('/odom', '/odom/local'),
        ],
        parameters=[mppi_params, {'use_sim_time': True}],
    )

    return LaunchDescription([mppi_controller])
