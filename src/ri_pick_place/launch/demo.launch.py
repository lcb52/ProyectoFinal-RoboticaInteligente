from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _eval_node(context):
    arguments = [
        '--pick', LaunchConfiguration('pick').perform(context),
        '--place', LaunchConfiguration('place').perform(context),
        '--n', LaunchConfiguration('n').perform(context),
    ]
    seed = LaunchConfiguration('seed').perform(context)
    if seed:
        arguments += ['--seed', seed]

    return [
        Node(
            package='ri_pick_place',
            executable='eval_policy',
            output='screen',
            arguments=arguments,
        )
    ]


def generate_launch_description():
    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('ur_simulation_gz'),
                'launch',
                'ur_sim_moveit.launch.py',
            ])
        ),
        launch_arguments={
            'ur_type': LaunchConfiguration('ur_type'),
            'use_sim_time': 'true',
        }.items(),
    )

    visualizer = Node(
        package='ri_pick_place',
        executable='task_visualizer',
        output='screen',
        arguments=[
            '--world', LaunchConfiguration('world'),
            '--rate', LaunchConfiguration('rate'),
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'ur_type', default_value='ur3e',
            description='Modelo de UR a simular'),
        DeclareLaunchArgument(
            'world', default_value='empty',
            description='Mundo de Gazebo para el visualizador'),
        DeclareLaunchArgument(
            'rate', default_value='30.0',
            description='Frecuencia de actualización del visualizador (Hz)'),
        DeclareLaunchArgument(
            'pick', default_value='mlp_policy_pick.pt',
            description='Ruta al modelo .pt de la política pick'),
        DeclareLaunchArgument(
            'place', default_value='mlp_policy_place.pt',
            description='Ruta al modelo .pt de la política place'),
        DeclareLaunchArgument(
            'n', default_value='5',
            description='Número de tareas a evaluar'),
        DeclareLaunchArgument(
            'seed', default_value='',
            description='Semilla aleatoria (vacío = aleatoria)'),
        DeclareLaunchArgument(
            'visualizer_delay', default_value='5.0',
            description='Segundos de espera antes de arrancar el visualizador'),
        DeclareLaunchArgument(
            'eval_delay', default_value='20.0',
            description='Segundos de espera antes de arrancar la evaluación'),

        simulation,
        TimerAction(
            period=LaunchConfiguration('visualizer_delay'),
            actions=[visualizer],
        ),
        TimerAction(
            period=LaunchConfiguration('eval_delay'),
            actions=[OpaqueFunction(function=_eval_node)],
        ),
    ])
