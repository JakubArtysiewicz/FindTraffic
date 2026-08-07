import cv2
import os
import time

from cameras.shmReader import ShmReader


class CalibrationCapture:


    def __init__(
        self,
        camera_id: int,
        buffer_size=20,
        width=640,
        height=480,
        channels=3
    ):

        self.camera_id = camera_id

        self.reader = ShmReader(
            camera_id,
            buffer_size=buffer_size,
            width=width,
            height=height,
            channels=channels
        )


        self.save_dir = (
            f"calibration/"
            f"camera{camera_id}"
        )


        os.makedirs(
            self.save_dir,
            exist_ok=True
        )


        self.image_id = 0



    def save_image(self, frame):

        path = (
            f"{self.save_dir}/"
            f"img_{self.image_id}.jpg"
        )


        cv2.imwrite(
            path,
            frame
        )


        print(
            "Zapisano:",
            path
        )


        self.image_id += 1



    def run(self):

        print(
            f"Calibration {self.camera_id} start"
        )


        while True:

            data = self.reader.get_latest_frame()


            if data is None:
                time.sleep(0.001)
                continue


            frame, frame_id, timestamp = data


            self.reader.last_frame_id = frame_id



            cv2.imshow(
                f"calibration camera {self.camera_id}",
                frame
            )


            key = cv2.waitKey(1) & 0xff


            if key == ord("s"):

                self.save_image(
                    frame
                )


            if key == ord("q"):

                break



        self.close()



    def close(self):

        print(
            f"Zamykanie kalibracji kamery {self.camera_id}"
        )

        self.reader.close()

        cv2.destroyAllWindows()