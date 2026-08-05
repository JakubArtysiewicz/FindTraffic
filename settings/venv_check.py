import sys
import importlib.metadata


REQUIRED_PACKAGES = {
    "numpy": "1.26.4",
    "opencv-python": "4.10.0.84",
    "ultralytics": None,
    "torch": None,
}


def get_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_python():
    version = sys.version_info

    print(f"Python: {version.major}.{version.minor}.{version.micro}")

    if version.major != 3 or version.minor != 11:
        print("⚠️ Zalecany Python 3.11")


def check_packages():
    print("\nSprawdzanie pakietów:")

    errors = False

    for package, required_version in REQUIRED_PACKAGES.items():

        installed = get_version(package)

        if installed is None:
            print(f"❌ {package} - BRAK")
            errors = True
            continue

        if required_version and installed != required_version:
            print(
                f"❌ {package}: {installed} "
                f"(wymagane {required_version})"
            )
            errors = True
        else:
            print(f"✅ {package}: {installed}")

    return errors


if __name__ == "__main__":

    check_python()

    failed = check_packages()

    if failed:
        print("\n❌ Środowisko niepoprawne!")
        exit(1)

    print("\n✅ Środowisko OK")