import cv2
import numpy as np


CALIBRATION_FILE = "camera2_calibration.npz"
IMAGE_FILE = "camera2/img_2.jpg"


data = np.load(
    CALIBRATION_FILE
)

camera_matrix = data["camera_matrix"]
distortion = data["distortion"]


img = cv2.imread(
    IMAGE_FILE
)

if img is None:
    raise RuntimeError(
        f"Nie można otworzyć: {IMAGE_FILE}"
    )


h, w = img.shape[:2]


new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix,
    distortion,
    (w, h),
    1,
    (w, h)
)


undistorted = cv2.undistort(
    img,
    camera_matrix,
    distortion,
    None,
    new_camera_matrix
)


cv2.imshow(
    "Original",
    img
)

cv2.imshow(
    "Undistorted",
    undistorted
)


cv2.waitKey(0)
cv2.destroyAllWindows()