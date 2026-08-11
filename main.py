from multiprocessing import Process
from cameras.camera import Camera
from yolo.yoloDetector import YoloDetector
from apriltags.aprilDetector import AprilDetector
from calibration.calibrationCapture import CalibrationCapture
from reId.reIdDetector import ReIDDetector

import time
from multiprocessing import shared_memory

cameras = [
    {
        "id": 0,
        "source": 0
    },
    # {
    #     "id": 2,
    #     "source": "http://192.168.1.171:9999/video"
    # }
]

def wait_for_shared_memory(name, timeout=60):

    start = time.time()

    while True:

        try:
            shm = shared_memory.SharedMemory(
                name=name
            )

            shm.close()

            print(
                f"SHM {name} gotowe"
            )

            return True

        except FileNotFoundError:

            if time.time() - start > timeout:
                return False

            time.sleep(0.1)

def run_reid_detector(camera_id):

    detector = ReIDDetector(
        camera_id=camera_id
    )

    try:
        detector.run()

    finally:
        detector.close()

def run_camera(camera_id, source):

    camera = Camera(
        camera_id=camera_id,
        source=source
    )

    try:
        camera.run()

    finally:
        camera.close()

def run_calibration(camera_id):

    calibration = CalibrationCapture(
        camera_id
    )

    calibration.run()

def run_yolo_detector(camera_id):

    detector = YoloDetector(
        camera_id=camera_id,
        pose_detector=False
    )

    try:
        detector.run()

    finally:
        detector.close()

def run_april_detector(camera_id):

    detector = AprilDetector(
        camera_id=camera_id
    )

    try:
        detector.run()

    finally:
        detector.close()

if __name__ == "__main__":

    processes = []

    for cam in cameras:

        p = Process(
            target=run_camera,
            args=(
                cam["id"],
                cam["source"]
            )
        )

        p.start()

        processes.append(p)

    ready_cameras = []

    for cam in cameras:

        shm_name = (
            f"camera{cam['id']}_buffer"
        )

        if wait_for_shared_memory(
            shm_name
        ):

            ready_cameras.append(
                cam["id"]
            )

        else:

            print(
                f"Kamera {cam['id']} nie utworzyła SHM"
            )

    for camera_id in ready_cameras:


        yolo = Process(
            target=run_yolo_detector,
            args=(
                camera_id,
            )
        )


        april = Process(
            target=run_april_detector,
            args=(
                camera_id,
            )
        )


        yolo.start()
        april.start()

        processes.append(yolo)
        processes.append(april)

        reid = Process(
            target=run_reid_detector,
            args=(
                camera_id,
            )
        )
        reid.start()
        processes.append(reid)

        # calibration = Process(
        #     target=run_calibration,
        #     args=(
        #         camera_id,
        #     )
        # )
        #
        # calibration.start()
        #
        # processes.append(
        #     calibration
        # )

    for p in processes:
        p.join()