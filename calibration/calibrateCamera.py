import cv2
import numpy as np
import glob
import os


# ilość narożników wewnątrz szachownicy
# np. plansza 10x7 pól -> narożniki 9x6
CHECKERBOARD = (7, 5)


# rzeczywisty rozmiar pola szachownicy
# np. 25mm
SQUARE_SIZE = 0.030


camera_id = 0


images_path = (
    f"camera{camera_id}/"
    "*.jpg"
)


images = glob.glob(images_path)


if len(images) == 0:
    raise Exception(
        "Nie znaleziono zdjęć"
    )


print(
    "Znaleziono zdjęć:",
    len(images)
)


# punkty 3D szachownicy
objp = np.zeros(
    (
        CHECKERBOARD[0] * CHECKERBOARD[1],
        3
    ),
    np.float32
)


objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)


objp *= SQUARE_SIZE



objpoints = []  # punkty 3D
imgpoints = []  # punkty 2D


img_size = None



for image_path in images:

    img = cv2.imread(
        image_path
    )

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )


    img_size = gray.shape[::-1]


    ret, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        None
    )


    if ret:

        print(
            "OK:",
            image_path
        )


        objpoints.append(
            objp
        )


        # dokładniejsze narożniki
        corners2 = cv2.cornerSubPix(
            gray,
            corners,
            (11,11),
            (-1,-1),
            (
                cv2.TERM_CRITERIA_EPS +
                cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001
            )
        )


        imgpoints.append(
            corners2
        )


    else:

        print(
            "Nie znaleziono szachownicy:",
            image_path
        )



print(
    "Poprawnych zdjęć:",
    len(objpoints)
)


if len(objpoints) < 10:
    raise Exception(
        "Za mało poprawnych zdjęć"
    )



ret, camera_matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    img_size,
    None,
    None
)



print("\nMacierz kamery:")
print(camera_matrix)


print("\nDystorsja:")
print(distortion)



np.savez(
    f"camera{camera_id}_calibration.npz",
    camera_matrix=camera_matrix,
    distortion=distortion,
    image_size=img_size
)



print(
    "Zapisano kalibrację"
)

print(
    f"\nReprojection error: {ret:.4f} px"
)