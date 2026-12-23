import rclpy
import cv2
import time
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO

class BagDetectorNode(Node):
    def __init__(self):
        super().__init__('bag_detector_node')
        self.declare_parameter('model_path', 'models/best.pt')
        self.declare_parameter('conf', 0.40)

        model_path = self.get_parameter('model_path').value
        self.conf = self.get_parameter('conf').value

        self.model = YOLO(model_path)
        self.bridge = CvBridge()
        self.sub = self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)
        self.pub = self.create_publisher(Image, '/bag_perception/annotated', 10)
        self.get_logger().info(f'Loaded YOLOv8-Seg model from: {model_path}')

    def draw_professional_hud(self, frame, bag_count, latency_ms):
        overlay = frame.copy()
        
        # Telemetry panel background
        cv2.rectangle(overlay, (12, 12), (360, 95), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        
        # Accent border
        cv2.rectangle(frame, (12, 12), (360, 95), (255, 200, 0), 2)
        
        # Telemetry Text
        cv2.putText(frame, "PERCEPTION PIPELINE | ROS 2 HUMBLE", (22, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Detected Bags: {bag_count}", (22, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        
        fps = 1000.0 / max(latency_ms, 1.0)
        cv2.putText(frame, f"Latency: {latency_ms:.1f} ms  |  FPS: {fps:.1f}", (22, 83),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        return frame

    def image_callback(self, msg):
        start_time = time.time()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        
        # Run YOLOv8-Seg inference
        results = self.model.predict(frame, conf=self.conf, verbose=False)
        res = results[0]

        # Standard plot compatible across ultralytics versions
        annotated = res.plot()
        
        latency_ms = (time.time() - start_time) * 1000.0
        bag_count = 0 if res.boxes is None else len(res.boxes)

        # Draw HUD overlay
        annotated = self.draw_professional_hud(annotated, bag_count, latency_ms)

        # Publish back to ROS 2 topic & display local GUI window
        self.pub.publish(self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8'))
        cv2.imshow('Container Bag Instance Segmentation', annotated)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = BagDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()