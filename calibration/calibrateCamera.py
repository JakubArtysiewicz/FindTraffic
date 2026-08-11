import cv2
import numpy as np
import glob
import os


def calibrate_camera():
    print("=== KALIBRACJA KAMERY ===\n")

    # -------------------------
    # Dane wejściowe
    # -------------------------

    camera_id = int(input("ID kamery: "))

    checkerboard_x = int(
        input("Liczba narożników szachownicy w poziomie: ")
    )

    checkerboard_y = int(
        input("Liczba narożników szachownicy w pionie: ")
    )

    square_size = float(
        input("Rozmiar jednego pola [m]: ")
    )

    images_dir = input(
        f"Katalog ze zdjęciami [camera{camera_id}]: "
    ).strip()

    if not images_dir:
        images_dir = f"camera{camera_id}"

    # -------------------------
    # Szukanie zdjęć
    # -------------------------

    images_path = os.path.join(images_dir, "*.jpg")
    images = glob.glob(images_path)

    if len(images) == 0:
        raise Exception(
            f"Nie znaleziono zdjęć w katalogu: {images_dir}"
        )

    print(f"\nZnaleziono zdjęć: {len(images)}")

    checkerboard = (
        checkerboard_x,
        checkerboard_y
    )

    # -------------------------
    # Punkty 3D szachownicy
    # -------------------------

    objp = np.zeros(
        (
            checkerboard_x * checkerboard_y,
            3
        ),
        np.float32
    )

    objp[:, :2] = np.mgrid[
        0:checkerboard_x,
        0:checkerboard_y
    ].T.reshape(-1, 2)

    objp *= square_size

    objpoints = []
    imgpoints = []

    img_size = None

    # -------------------------
    # Analiza zdjęć
    # -------------------------

    for image_path in images:

        img = cv2.imread(image_path)

        if img is None:
            print("Nie można wczytać:", image_path)
            continue

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        img_size = gray.shape[::-1]

        ret, corners = cv2.findChessboardCorners(
            gray,
            checkerboard,
            None
        )

        if ret:

            print("OK:", image_path)

            objpoints.append(objp)

            corners2 = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                (
                    cv2.TERM_CRITERIA_EPS
                    + cv2.TERM_CRITERIA_MAX_ITER,
                    30,
                    0.001
                )
            )

            imgpoints.append(corners2)

        else:

            print(
                "Nie znaleziono szachownicy:",
                image_path
            )

    # -------------------------
    # Sprawdzenie danych
    # -------------------------

    print(
        f"\nPoprawnych zdjęć: {len(objpoints)}"
    )

    if len(objpoints) < 10:
        raise Exception(
            "Za mało poprawnych zdjęć. "
            "Potrzeba przynajmniej 10."
        )

    # -------------------------
    # Kalibracja
    # -------------------------

    print("\nKalibruję kamerę...")

    ret, camera_matrix, distortion, rvecs, tvecs = (
        cv2.calibrateCamera(
            objpoints,
            imgpoints,
            img_size,
            None,
            None
        )
    )

    # -------------------------
    # Wyniki
    # -------------------------

    print("\n=== WYNIK ===")

    print("\nMacierz kamery:")
    print(camera_matrix)

    print("\nDystorsja:")
    print(distortion)

    print(
        f"\nReprojection error: {ret:.4f} px"
    )

    # -------------------------
    # Zapis
    # -------------------------

    output_path = (
        f"camera{camera_id}_calibration.npz"
    )

    np.savez(
        output_path,
        camera_matrix=camera_matrix,
        distortion=distortion,
        image_size=img_size
    )

    print(
        f"\nZapisano kalibrację do:"
        f"\n{output_path}"
    )

    return {
        "camera_id": camera_id,
        "camera_matrix": camera_matrix,
        "distortion": distortion,
        "image_size": img_size,
        "reprojection_error": ret
    }


if __name__ == "__main__":
    calibrate_camera()