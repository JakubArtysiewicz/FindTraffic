import cv2
import struct
from multiprocessing import shared_memory
import time


class Camera:
    HEADER_FORMAT = "QdQ"
    HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
    def __init__(
        self,
        camera_id: int,
        source=0,
        buffer_size=20
    ):
        self.camera_id = camera_id
        self.shm_name = f"camera{camera_id}_buffer"
        self.buffer_size = buffer_size
        self.cap = None
        self.source = source

        while True:

            if isinstance(self.source, str):
                self.cap = cv2.VideoCapture(
                    self.source
                )
            else:
                self.cap = cv2.VideoCapture(
                    self.source,
                    cv2.CAP_DSHOW
                )

            self.cap.set(cv2.CAP_PROP_FPS, 30)

            if not self.cap.isOpened():
                print("Nie można otworzyć kamery, ponawiam...")
                time.sleep(1)
                continue

            ret, frame = self.cap.read()

            if ret:
                break

            print("Nie udało się pobrać pierwszej klatki, ponawiam...")
            self.cap.release()
            time.sleep(1)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Nie można otworzyć kamery {source}"
            )

        ret, frame = self.cap.read()

        if not ret:
            raise RuntimeError(
                "Nie udało się pobrać pierwszej klatki."
            )

        self.camera_height, self.camera_width, self.camera_channels = frame.shape

        self.frame_size = (
            self.camera_width *
            self.camera_height *
            self.camera_channels
        )

        self.slot_size = (
            self.HEADER_SIZE +
            self.frame_size
        )

        self.total_size = (
            self.slot_size *
            self.buffer_size
        )

        try:
            print(
                "Tworzę SHM",
                self.shm_name,
                flush=True
            )
            self.shm = shared_memory.SharedMemory(
                name=self.shm_name,
                create=True,
                size=self.total_size
            )

        except FileExistsError:

            old = shared_memory.SharedMemory(
                name=self.shm_name
            )

            old.close()
            old.unlink()


            self.shm = shared_memory.SharedMemory(
                name=self.shm_name,
                create=True,
                size=self.total_size
            )

        self.buffer = self.shm.buf

    def run(self):

        print(
            f"Kamera {self.camera_id} uruchomiona."
        )

        write_index = 0
        frame_id = 0

        while True:

            ret, frame = self.cap.read()

            if not ret:
                continue

            slot_offset = (
                    write_index *
                    self.slot_size
            )

            version = frame_id * 2 + 1

            struct.pack_into(
                self.HEADER_FORMAT,
                self.buffer,
                slot_offset,
                version,
                time.time(),
                frame_id
            )
            pixels_offset = (
                    slot_offset +
                    self.HEADER_SIZE
            )

            self.buffer[
                pixels_offset:
                pixels_offset + self.frame_size
            ] = frame.reshape(-1)

            version = frame_id * 2 + 2

            struct.pack_into(
                self.HEADER_FORMAT,
                self.buffer,
                slot_offset,
                version,
                time.time(),
                frame_id
            )

            frame_id += 1

            write_index = ( write_index + 1) % self.buffer_size

    def close(self):
        print(f"Zamykanie kamery {self.camera_id}")

        if self.cap:
            self.cap.release()

        if self.shm:
            self.shm.close()
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
