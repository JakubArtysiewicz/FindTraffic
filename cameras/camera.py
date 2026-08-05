import cv2
from redis_client import redis_client
import time
import json


class Camera:
    def __init__(
        self,
        camera_id: int,
        source=0,
        jpeg_quality=80,
        stream_name="camera_stream",
    ):
        self.camera_id = camera_id
        self.source = source
        self.stream_name = stream_name
        self.jpeg_quality = jpeg_quality

        self.redis = redis_client
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise RuntimeError(f"Nie można otworzyć kamery {source}")

    def run(self):
        print(f"Kamera {self.camera_id} uruchomiona.")

        while True:
            ret, frame = self.cap.read()

            if not ret:
                time.sleep(0.05)
                continue

            success, encoded = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
            )

            if not success:
                continue

            metadata = {
                "camera_id": self.camera_id,
                "timestamp": time.time(),
                "width": frame.shape[1],
                "height": frame.shape[0],
                "format": "jpg",
            }

            self.redis.xadd(
                self.stream_name,
                {
                    "metadata": json.dumps(metadata),
                    "frame": encoded.tobytes(),
                },
                maxlen=1000,          # maksymalnie 1000 klatek
                approximate=True      # szybsze przycinanie
            )
            # cv2.imshow(
            #     f"kamera nr: {self.camera_id}",
            #     frame,
            # )
            #
            # if cv2.waitKey(1) == ord("q"):
            #     break

    def close(self):
        self.cap.release()
        # cv2.destroyAllWindows()
