
import os
import sys
import zipfile
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "member5_upload.zip"

OUTPUT_DIR = Path(r"D:\BERT_Outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIMEOUT = 120

DOWNLOAD_FILES = [
    "best_model.pt",
    "training_history.csv",
    "training_config.json",
    "training_summary.json",
]


def read_env():
    env = {}

    env_file = ROOT / ".env"

    if not env_file.exists():
        raise FileNotFoundError(".env file not found")

    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")

    return env


config = read_env()

API_URL = config["KAGGLE_API_URL"].rstrip("/")
API_KEY = config["API_KEY"]

HEADERS = {"x-api-key": API_KEY}


def create_project_zip():
    """Package only the files needed for Member 5 training."""

    files = []

    folders = [
        ROOT / "submission" / "preprocessing",
        ROOT / "submission" / "bert_fine_tune",
    ]

    for folder in folders:
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files.append(path)

    data_dir = ROOT / "data" / "processed" / "rotten_tomatoes"

    for split in ["train.csv", "validation.csv", "test.csv"]:
        path = data_dir / split

        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")

        files.append(path)

    with zipfile.ZipFile(
        ZIP_PATH,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        for path in files:
            archive.write(path, path.relative_to(ROOT))

    print(f"Package created: {ZIP_PATH.name}")
    print(f"Files included: {len(files)}")
    print(f"Package size: {ZIP_PATH.stat().st_size / 1e6:.2f} MB")


def check_connection():
    response = requests.get(
        f"{API_URL}/health",
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    print("Connection:", response.json())

    response = requests.get(
        f"{API_URL}/gpu-info",
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    print("GPU information:")
    print(response.json())


def upload_project():
    create_project_zip()

    with open(ZIP_PATH, "rb") as file:
        response = requests.post(
            f"{API_URL}/upload",
            headers=HEADERS,
            files={
                "file": (
                    ZIP_PATH.name,
                    file,
                    "application/zip"
                )
            },
            timeout=TIMEOUT,
        )

    response.raise_for_status()

    print("Upload result:")
    print(response.json())


def start_training():
    payload = {
        "script": "submission/bert_fine_tune/train_bert.py",
        "args": [],
    }

    response = requests.post(
        f"{API_URL}/train/start",
        headers=HEADERS,
        json=payload,
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    print("Training start result:")
    print(response.json())


def show_status():
    response = requests.get(
        f"{API_URL}/train/status",
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    print(response.json())


def show_logs():
    response = requests.get(
        f"{API_URL}/train/logs",
        headers=HEADERS,
        params={"lines": 100},
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    print(response.text)


def show_outputs():
    response = requests.get(
        f"{API_URL}/outputs",
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    print(response.json())


def download_output(name):
    """Download a file using streaming to D drive."""

    if Path(name).name != name:
        raise ValueError("Please provide a file name only.")

    destination = OUTPUT_DIR / name
    temporary_file = OUTPUT_DIR / (name + ".part")

    url = f"{API_URL}/download/{name}"

    print(f"Downloading {name} to {destination}...")

    for attempt in range(1, 4):

        try:
            if temporary_file.exists():
                temporary_file.unlink()

            with requests.get(
                url,
                headers=HEADERS,
                stream=True,
                timeout=(30, 300),
            ) as response:

                response.raise_for_status()

                total = int(
                    response.headers.get("content-length", 0)
                )

                downloaded = 0

                with open(temporary_file, "wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=4 * 1024 * 1024
                    ):

                        if chunk:
                            file.write(chunk)
                            downloaded += len(chunk)

                            if total:
                                percent = downloaded * 100 / total

                                print(
                                    f"\rDownloaded: {percent:.1f}% "
                                    f"({downloaded / 1e6:.1f} MB)",
                                    end="",
                                    flush=True,
                                )

            temporary_file.replace(destination)

            print(f"\nDownload completed: {destination}")
            print(
                f"File size: {destination.stat().st_size / 1e6:.2f} MB"
            )

            return

        except Exception as error:

            print(f"\nAttempt {attempt}/3 failed: {error}")

            if temporary_file.exists():
                try:
                    temporary_file.unlink()
                except PermissionError:
                    print("Close any program using the temporary file.")
                    raise

            if attempt == 3:
                raise

            print("Retrying...")


def download_all():
    """Download all important training outputs."""

    for name in DOWNLOAD_FILES:
        print("\n" + "=" * 50)

        try:
            download_output(name)

        except requests.HTTPError as error:
            print(f"Could not download {name}: {error}")

    print("\nDownload process finished.")


def watch_training():
    print(
        "Watching BERT training live... "
        "Press Ctrl+C to stop watching.\n"
    )

    last_log = ""

    try:
        while True:

            response = requests.get(
                f"{API_URL}/train/logs",
                headers=HEADERS,
                params={"lines": 1000},
                timeout=30,
            )

            response.raise_for_status()

            current_log = response.text

            if current_log.startswith(last_log):
                new_content = current_log[len(last_log):]
            else:
                new_content = current_log

            if new_content:
                print(new_content, end="", flush=True)
                last_log = current_log

            time.sleep(2)

    except KeyboardInterrupt:
        print(
            "\nStopped watching. "
            "Training continues on Kaggle."
        )


if __name__ == "__main__":

    commands = {
        "check": check_connection,
        "upload": upload_project,
        "start": start_training,
        "status": show_status,
        "logs": show_logs,
        "outputs": show_outputs,
        "watch": watch_training,
        "download-all": download_all,
    }

    if len(sys.argv) < 2:
        print(
            "Commands: check, upload, start, status, "
            "logs, outputs, watch, download, download-all"
        )
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "download":

        if len(sys.argv) < 3:
            print("Usage: python remote_train.py download FILE_NAME")
            sys.exit(1)

        download_output(sys.argv[2])

    elif command in commands:
        commands[command]()

    else:
        print(f"Unknown command: {command}")
        sys.exit(1)