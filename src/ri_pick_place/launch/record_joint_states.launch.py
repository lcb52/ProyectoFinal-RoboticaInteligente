import os.path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _record_node(context):
    arguments = [
        '--output', LaunchConfiguration('output').perform(context),
        '--prefix', LaunchConfiguration('prefix').perform(context),
        '--n', LaunchConfiguration('n').perform(context),
        '--hz', LaunchConfiguration('hz').perform(context),
        '--vel', LaunchConfiguration('vel').perform(context),
        '--accel', LaunchConfiguration('accel').perform(context),
    ]
    seed = LaunchConfiguration('seed').perform(context)
    if seed:
        arguments += ['--seed', seed]

    return [
        Node(
            package='ri_pick_place',
            executable='record_joint_states',
            output='screen',
            arguments=arguments,
        )
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'n', default_value='20',
            description='Número de demostraciones completas pick+place'),
        DeclareLaunchArgument(
            'output',
            default_value=os.path.join(os.path.expanduser('~'), 'ros2_ws', 'demos'),
            description='Directorio de salida de los CSV'),
        DeclareLaunchArgument(
            'prefix', default_value='demo',
            description='Prefijo de los ficheros de salida'),
        DeclareLaunchArgument(
            'hz', default_value='50.0',
            description='Frecuencia de grabación en Hz'),
        DeclareLaunchArgument(
            'seed', default_value='',
            description='Semilla aleatoria (vacío = aleatoria)'),
        DeclareLaunchArgument(
            'vel', default_value='0.3',
            description='Escala de velocidad MoveIt [0-1]'),
        DeclareLaunchArgument(
            'accel', default_value='0.3',
            description='Escala de aceleración MoveIt [0-1]'),
        OpaqueFunction(function=_record_node),
    ])
