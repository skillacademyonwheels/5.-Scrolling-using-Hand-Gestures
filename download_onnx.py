"""Download the MediaPipe Hand Detection ONNX package."""

from pathlib import Path
import json
import urllib.request
import zipfile


RELEASE_ASSETS_URL = (
    "https://huggingface.co/qualcomm/MediaPipe-Hand-Detection/"
    "raw/main/release_assets.json"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "models"


def read_release_assets() -> dict:
    with urllib.request.urlopen(RELEASE_ASSETS_URL) as response:
        return json.load(response)


def download_model() -> list[Path]:
    assets = read_release_assets()
    download_url = assets["precisions"]["float"]["universal_assets"]["onnx"]["download_url"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUTPUT_DIR / "mediapipe_hand-onnx-float.zip"

    print(f"Downloading {download_url}")
    urllib.request.urlretrieve(download_url, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(OUTPUT_DIR)

    zip_path.unlink()
    extracted = sorted(
        path for path in OUTPUT_DIR.rglob("*") if path.suffix.lower() == ".onnx"
    )

    if not extracted:
        raise RuntimeError("The downloaded package did not contain an ONNX model.")

    print("Downloaded model file(s):")
    for path in extracted:
        print(f"- {path}")
    return extracted


if __name__ == "__main__":
    download_model()