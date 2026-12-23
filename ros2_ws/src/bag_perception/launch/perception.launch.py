from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    camera_topic = LaunchConfiguration('camera_topic')
    model_path = LaunchConfiguration('model_path')
    conf_threshold = LaunchConfiguration('conf_threshold')
    iou_threshold = LaunchConfiguration('iou_threshold')
    imgsz = LaunchConfiguration('imgsz')
    device = LaunchConfiguration('device')
    show_window = LaunchConfiguration('show_window')

    return LaunchDescription([
        DeclareLaunchArgument(
            'camera_topic',
            default_value='/camera/image_raw',
            description='Input RGB image topic',
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value='models/best.pt',
            description='Path to trained YOLOv8-Seg weights',
        ),
        DeclareLaunchArgument(
            'conf_threshold',
            default_value='0.40',
            description='Detection confidence threshold',
        ),
        DeclareLaunchArgument(
            'iou_threshold',
            default_value='0.45',
            description='NMS IoU threshold',
        ),
        DeclareLaunchArgument(
            'imgsz',
            default_value='512',
            description='Inference image size',
        ),
        DeclareLaunchArgument(
            'device',
            default_value='auto',
            description='Inference device: auto, cpu, or xpu (Intel GPU via OpenVINO)',
        ),
        DeclareLaunchArgument(
            'show_window',
            default_value='false',
            description='Whether to open an OpenCV display window',
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='camera_bridge',
            arguments=[
                '/camera/image_raw@sensor_msgs/msg/Image[ignition.msgs.Image',
            ],
            output='screen',
        ),
        Node(
            package='bag_perception',
            executable='bag_detection_node',
            name='bag_detection_node',
            parameters=[{
                'camera_topic': camera_topic,
                'model_path': model_path,
                'conf_threshold': conf_threshold,
                'iou_threshold': iou_threshold,
                'imgsz': imgsz,
                'device': device,
                'show_window': show_window,
            }],
            output='screen',
        ),
    ])

