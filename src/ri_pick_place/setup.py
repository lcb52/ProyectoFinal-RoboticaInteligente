import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'ri_pick_place'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='luna',
    maintainer_email='luna@example.com',
    description=(
        'Demo pick-and-place con imitation learning sobre UR3e: evaluación de '
        'políticas, generación de demostraciones y visualización en Gazebo.'
    ),
    license='MIT',
    entry_points={
        'console_scripts': [
            'eval_policy = ri_pick_place.eval_policy:main',
            'record_joint_states = ri_pick_place.record_joint_states:main',
            'task_visualizer = ri_pick_place.task_visualizer:main',
        ],
    },
)
