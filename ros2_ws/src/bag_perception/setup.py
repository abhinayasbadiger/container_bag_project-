from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'bag_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Abhinaya',
    maintainer_email='abhinaya@example.com',
    description='ROS 2 Humble YOLOv8-Seg perception for container bag detection and segmentation',
    license='MIT',
    entry_points={
        'console_scripts': [
            'bag_detection_node = bag_perception.bag_detection_node:main',
            'camera_node = bag_perception.camera_node:main',
        ],
    },
)

