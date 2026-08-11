import cv2
import struct
import time

from cameras.shmReader import ShmReader
from redis_client import redis_client

from ultralytics import YOLO

class YoloDetector:

    HEADER_FORMAT = "QdQ"
    HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

    def __init__(
        self,
        camera_id: int,
        pose_detector: False,
        buffer_size=20,
        width=640,
        height=480,
        channels=3
    ):

        self.camera_id = camera_id

        self.buffer_size = buffer_size

        self.reader = ShmReader(
            camera_id,
            buffer_size=buffer_size,
            width=width,
            height=height,
            channels=channels
        )

        if pose_detector:
            self.model = YOLO("yolo11n-pose.pt")

        else:
            self.model = YOLO("yolo11n.pt")


    def run(self):

        while True:
            data = self.reader.get_latest_frame()

            if data is None:
                time.sleep(0.001)
                continue

            frame, frame_id, timestamp = data

            self.reader.last_frame_id = frame_id

            results = self.model.track(
                frame,
                persist=True,
                classes=[0],
                tracker="yolo/custombotsort.yaml",
                conf=0.5
            )

            output = results[0].plot()

            boxes = results[0].boxes

            if boxes.id is not None:

                for i, box in enumerate(boxes.xyxy):
                    x1, y1, x2, y2 = map(
                        int,
                        box.cpu().numpy()
                    )

                    local_id = int(
                        boxes.id[i].item()
                    )

                    redis_client.hset(
                        f"yolo:camera:{self.camera_id}",
                        mapping={
                            "camera_id": self.camera_id,
                            "local_id": local_id,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "timestamp": time.time()
                        }
                    )

            cv2.imshow(
                f"yolo camera {self.camera_id}",
                output
            )

            if cv2.waitKey(1) & 0xff == ord("q"):
                break

        self.close()

    def close(self):
        print(
            f"Zamykanie detektora kamery {self.camera_id}"
        )
        self.reader.close()
        cv2.destroyAllWindows()