import cv2
import numpy as np
import torch
import torchreid
import time

from PIL import Image
from torchreid.reid.data.transforms import build_transforms

from cameras.shmReader import ShmReader
from redis_client import redis_client

class ReIDDetector:

    def __init__(
        self,
        camera_id: int,
        buffer_size=20,
        width=640,
        height=480,
        channels=3
    ):
        self.camera_id = camera_id

        self.last_embedding_time = {}

        self.embedding_interval = 0.5

        self.reader = ShmReader(
            camera_id,
            buffer_size=buffer_size,
            width=width,
            height=height,
            channels=channels
        )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            f"ReID kamera {camera_id}, device: {self.device}"
        )

        # OSNet
        self.model = torchreid.models.build_model(
            name="osnet_x1_0",
            num_classes=1000,
            pretrained=True
        )

        self.model.to(self.device)
        self.model.eval()

        # Transformacje używane przez Torchreid
        _, self.transform = build_transforms(
            height=256,
            width=128
        )

    def get_embedding(self, person):

        if person is None or person.size == 0:
            return None

        # BGR -> RGB
        person = cv2.cvtColor(
            person,
            cv2.COLOR_BGR2RGB
        )

        # numpy.ndarray -> PIL.Image
        person = Image.fromarray(person)

        # transform
        person = self.transform(person)

        # batch
        person = person.unsqueeze(0)

        # GPU / CPU
        person = person.to(self.device)

        with torch.no_grad():
            embedding = self.model(person)

        embedding = embedding.cpu().numpy()[0]

        # L2 normalization
        embedding = embedding / (
                np.linalg.norm(embedding) + 1e-12
        )

        return embedding

    def run(self):

        print(
            f"[REID {self.camera_id}] uruchomiony"
        )

        while True:

            keys = redis_client.keys(
                f"yolo:camera:{self.camera_id}"
            )

            if not keys:
                print(
                    f"[REID {self.camera_id}] brak osób w Redis"
                )

                time.sleep(1)
                continue

            print(
                f"[REID {self.camera_id}] znaleziono {len(keys)} osób"
            )

            data = self.reader.get_latest_frame()

            if data is None:
                print(
                    f"[REID {self.camera_id}] brak klatki SHM"
                )

                time.sleep(0.1)
                continue

            frame, frame_id, timestamp = data

            print(
                f"[REID {self.camera_id}] klatka {frame_id}"
            )

            for key in keys:

                person_data = redis_client.hgetall(key)

                if not person_data:
                    continue

                print(
                    f"[REID {self.camera_id}] dane:",
                    person_data
                )

                local_id = int(
                    person_data[b"local_id"]
                )

                x1 = int(
                    person_data[b"x1"]
                )

                y1 = int(
                    person_data[b"y1"]
                )

                x2 = int(
                    person_data[b"x2"]
                )

                y2 = int(
                    person_data[b"y2"]
                )

                h, w = frame.shape[:2]

                x1 = max(0, min(x1, w))
                x2 = max(0, min(x2, w))

                y1 = max(0, min(y1, h))
                y2 = max(0, min(y2, h))

                if x2 <= x1 or y2 <= y1:
                    print(
                        f"[REID {self.camera_id}] "
                        f"nieprawidlowy bbox"
                    )

                    continue

                person = frame[
                    y1:y2,
                    x1:x2
                ]

                now = time.time()

                last_time = self.last_embedding_time.get(
                    local_id,
                    0
                )

                if now - last_time < self.embedding_interval:
                    continue

                self.last_embedding_time[local_id] = now

                embedding = self.get_embedding(
                    person
                )


                if embedding is None:
                    print(
                        f"[REID {self.camera_id}] "
                        f"embedding = None"
                    )

                    continue

                redis_client.xadd(
                    f"reid:camera:{self.camera_id}",
                    {
                        "camera_id": str(self.camera_id),
                        "local_id": str(local_id),
                        "embedding": embedding.astype(
                            np.float32
                        ).tobytes(),
                        "timestamp": str(time.time())
                    }
                )
            time.sleep(0.1)

    def close(self):

        print(
            f"Zamykanie ReID kamery "
            f"{self.camera_id}"
        )

        self.reader.close()