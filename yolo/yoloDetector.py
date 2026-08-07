import cv2
import struct
import time

import numpy as np
from multiprocessing import shared_memory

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

        self.width = width
        self.height = height
        self.channels = channels


        self.frame_size = (
            width *
            height *
            channels
        )


        self.slot_size = (
            self.HEADER_SIZE +
            self.frame_size
        )


        self.shm = shared_memory.SharedMemory(
            name=f"camera{camera_id}_buffer"
        )


        self.buffer = self.shm.buf

        if pose_detector:
            self.model = YOLO("yolo11n-pose.pt")

        else:
            self.model = YOLO("yolo11n.pt")

        self.last_frame_id = -1



    def get_latest_frame(self):

        newest = None

        for i in range(self.buffer_size):

            offset = i * self.slot_size

            version1, timestamp, frame_id = struct.unpack_from(
                self.HEADER_FORMAT,
                self.buffer,
                offset
            )

            if version1 % 2 == 1:
                continue

            if frame_id <= self.last_frame_id:
                continue

            pixels_offset = (
                offset +
                self.HEADER_SIZE
            )

            frame = np.frombuffer(
                self.buffer[
                    pixels_offset:
                    pixels_offset + self.frame_size
                ],
                dtype=np.uint8
            ).reshape(
                self.height,
                self.width,
                self.channels
            )

            version2 = struct.unpack_from(
                "Q",
                self.buffer,
                offset
            )[0]

            if version1 != version2:
                continue

            newest = (
                frame.copy(),
                frame_id,
                timestamp
            )
        return newest

    def run(self):

        while True:
            data = self.get_latest_frame()

            if data is None:
                time.sleep(0.001)
                continue

            frame, frame_id, timestamp = data

            self.last_frame_id = frame_id

            results = self.model.track(
                frame,
                persist=True,
                classes=[0],
                tracker="yolo/custombotsort.yaml",
                conf=0.5
            )

            output = results[0].plot()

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
        self.shm.close()
        cv2.destroyAllWindows()