import cv2
import struct
import time

from cameras.shmReader import ShmReader
from pupil_apriltags import Detector


class AprilDetector:

    HEADER_FORMAT = "QdQ"
    HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

    def __init__(
        self,
        camera_id: int,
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

        self.detector = Detector(
            families="tag36h11"
        )

    def run(self):

        while True:

            data = self.reader.get_latest_frame()

            if data is None:
                time.sleep(0.001)
                continue

            frame, frame_id, timestamp = data

            self.reader.last_frame_id = frame_id

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            tags = self.detector.detect(gray)

            output = frame.copy()

            for tag in tags:

                corners = tag.corners.astype(int)

                cv2.polylines(
                    output,
                    [corners],
                    True,
                    (0, 255, 0),
                    2
                )

                center = tuple(
                    tag.center.astype(int)
                )

                cv2.circle(
                    output,
                    center,
                    5,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    output,
                    f"ID {tag.tag_id}",
                    (center[0], center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )

                print(
                    f"ID: {tag.tag_id}, "
                    f"x={tag.center[0]:.1f}, "
                    f"y={tag.center[1]:.1f}"
                    ,flush=True
                )

            cv2.imshow(
                f"April camera {self.camera_id}",
                output
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.close()

    def close(self):
        print(
            f"Zamykanie detektora AprilTag kamery {self.camera_id}"
        )
        self.shm.close()
        cv2.destroyAllWindows()