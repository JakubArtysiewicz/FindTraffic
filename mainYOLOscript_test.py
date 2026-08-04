from ultralytics import YOLO
import cv2


model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)


while True:
    ret, frame = cap.read()

    if not ret:
        break


    results = model.track(
        frame,
        persist=True,
        tracker="botsort.yaml",
        classes=[0]  # tylko osoby
    )


    annotated = results[0].plot()


    # pobieranie ID
    boxes = results[0].boxes

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy()

        for id in ids:
            print(
                "Osoba ID:",
                int(id)
            )


    cv2.imshow(
        "YOLO BoT-SORT",
        annotated
    )


    if cv2.waitKey(1) == 27:
        break


cap.release()
cv2.destroyAllWindows()