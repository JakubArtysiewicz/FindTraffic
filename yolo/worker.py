from redis_client import redis_client
import json
import cv2
import numpy as np
from ultralytics import YOLO


CAMERA_STREAM = "camera_stream"
DETECTION_STREAM = "detections_stream"


model = YOLO("yolo11n.pt")


def decode_frame(data):
    frame_bytes = data[b"frame"]

    array = np.frombuffer(
        frame_bytes,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        array,
        cv2.IMREAD_COLOR
    )

    return frame

def process_frame(frame):

    results = model.track(
        frame,
        persist=True,
        tracker="yolo/customBotSort.yaml",
        classes=[0],
        verbose=False
    )


    persons = []

    boxes = results[0].boxes

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy()

        xyxy = boxes.xyxy.cpu().numpy()

        confs = boxes.conf.cpu().numpy()


        for person_id, box, conf in zip(
            ids,
            xyxy,
            confs
        ):

            x1, y1, x2, y2 = map(
                int,
                box
            )


            person = {
                "id": int(person_id),
                "bbox": [
                    x1,
                    y1,
                    x2,
                    y2
                ],
                "confidence": float(conf)
            }


            persons.append(person)


            print(
                "Osoba ID:",
                int(person_id),
                "bbox:",
                x1,
                y1,
                x2,
                y2
            )


    annotated = results[0].plot()


    return persons, annotated



def run():

    print("YOLO worker start")

    last_id = "0"


    while True:

        messages = redis_client.xread(
            {
                CAMERA_STREAM: last_id
            },
            block=0
        )


        for stream, entries in messages:

            for message_id, data in entries:

                last_id = message_id


                metadata = json.loads(
                    data[b"metadata"].decode("utf-8")
                )


                frame = decode_frame(data)


                persons, annotated = process_frame(frame)


                output = {
                    "camera_id": metadata["camera_id"],
                    "timestamp": metadata["timestamp"],
                    "persons": persons
                }


                redis_client.xadd(
                    DETECTION_STREAM,
                    {
                        "data": json.dumps(output)
                    }
                )


                cv2.imshow(
                    "YOLO BoT-SORT",
                    annotated
                )


                if cv2.waitKey(1) == 27:
                    return



if __name__ == "__main__":
    run()