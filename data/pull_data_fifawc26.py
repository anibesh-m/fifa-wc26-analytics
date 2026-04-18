import kagglehub
import os
import shutil
import zipfile
import logging


def download_dataset(dataset: str) -> str:
    # Suppress noisy version-check banner in kagglehub 0.2.x on Python 3.8.
    logging.getLogger("kagglehub.clients").setLevel(logging.WARNING)
    return kagglehub.dataset_download(dataset)


# Download latest version
path = download_dataset("martj42/international-football-results-from-1872-to-2017")

dest_dir = os.path.dirname(__file__)

if not os.path.exists(path):
    raise FileNotFoundError(f"Downloaded path not found: {path}")

# If it's a zip archive, extract into the script folder and remove the archive
if zipfile.is_zipfile(path):
    with zipfile.ZipFile(path, "r") as z:
        z.extractall(dest_dir)
    try:
        os.remove(path)
    except OSError:
        pass
# If it's a directory, move its contents into the script folder
elif os.path.isdir(path):
    for entry in os.listdir(path):
        src = os.path.join(path, entry)
        dst = os.path.join(dest_dir, entry)
        if os.path.exists(dst):
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            else:
                os.remove(dst)
        shutil.move(src, dst)
    try:
        os.rmdir(path)
    except OSError:
        pass
# Otherwise move the file into the script folder
else:
    shutil.move(path, dest_dir)