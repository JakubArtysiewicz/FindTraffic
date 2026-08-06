from pupil_apriltags import Detector
import cv2


class AprilDetector:

    def __init__(self):
        self.detector = Detector(
            families="tag36h11"
        )

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.detector.detect(gray)