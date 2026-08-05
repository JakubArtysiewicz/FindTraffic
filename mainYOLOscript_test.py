from ultralytics import YOLO
from torchvision import transforms
import cv2

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
])

def cropping(boxes,frame):
    x1, y1, x2, y2 = map(int, boxes.xyxy[0])
    person_crop = frame[y1:y2, x1:x2]
    person_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
    image = transform(person_crop).unsqueeze(0)
    cv2.imshow("", person_crop)

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="customBotSort.yaml",
        classes=[0]  # tylko osoby
    )

    annotated = results[0].plot()

    # pobieranie ID
    boxes = results[0].boxes

    cropping(boxes, frame)

    print(boxes)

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