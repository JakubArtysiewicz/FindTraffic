from multiprocessing import Process

from cameras.camera import Camera
from yolo.yoloDetector import YoloDetector
from apriltags.aprilDetector import AprilDetector

import time
from multiprocessing import shared_memory

camera_id = 0
source = 0

def wait_for_shared_memory(name, timeout=60):

    start = time.time()

    while True:

        try:
            shm = shared_memory.SharedMemory(
                name=name
            )

            shm.close()
            return True

        except FileNotFoundError:

            if time.time() - start > timeout:
                return False

            time.sleep(0.1)

def run_camera(camera_id, source):

    camera = Camera(
        camera_id=camera_id,
        source=source
    )

    try:
        camera.run()

    finally:
        camera.close()

def run_april_detector(camera_id):
    detector = AprilDetector(
        camera_id=camera_id,
    )
    try:
        detector.run()

    finally:
        detector.close()

def run_yolo_detector(camera_id):

    detector = YoloDetector(
        camera_id=camera_id,
        model="yolo11n.pt"
    )

    try:
        detector.run()

    finally:
        detector.close()


if __name__ == "__main__":

    camera_process = Process(
        target=run_camera,
        args=(camera_id, source)
    )

    camera_process.start()

    if wait_for_shared_memory(
        f"camera{camera_id}_buffer"
    ):

        yolo_detector_process = Process(
            target=run_yolo_detector,
            args=(camera_id,)
        )

        april_detector_process = Process(
            target=run_april_detector,
            args=(camera_id,)
        )

        yolo_detector_process.start()
        april_detector_process.start()

        camera_process.join()
        yolo_detector_process.join()
        april_detector_process.join()

    else:

        print(
            "Kamera nie utworzyła Shared Memory"
        )