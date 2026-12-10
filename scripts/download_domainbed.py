"""Download the author-published OfficeHome archive with a resumable transfer."""
from pathlib import Path
import shutil
from zipfile import ZipFile

import requests

OFFICE_HOME_URL = (
    "https://drive.google.com/uc?export=download&id=0B81rNlvomiwed0V1YUxQdC1uOTg"
    "&resourcekey=0-2SNWq0CDAuWOBRRBL7ZZsw"
)
OFFICE_HOME_BYTES = 1_132_166_928


def download_officehome(root: Path) -> Path:
    from bs4 import BeautifulSoup

    folder = root / "officehome"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "OfficeHomeDataset_10072016.zip"
    partial = archive.with_suffix(".part")
    if not archive.exists():
        size = partial.stat().st_size if partial.exists() else 0
        if shutil.disk_usage(root.parent).free < 2 * OFFICE_HOME_BYTES - size + 256 * 1024**2:
            raise OSError("Insufficient disk for OfficeHome archive and extraction")
        if size > OFFICE_HOME_BYTES:
            raise ValueError("Oversized OfficeHome partial archive")
        if size < OFFICE_HOME_BYTES:
            with requests.Session() as session:
                landing = session.get(OFFICE_HOME_URL, timeout=30)
                landing.raise_for_status()
                form = BeautifulSoup(landing.text, "html.parser").find("form", id="download-form")
                if form is None or form["action"] != "https://drive.usercontent.google.com/download":
                    raise RuntimeError("Unexpected author download confirmation endpoint")
                params = {item["name"]: item["value"] for item in form.select("input[name][value]")}
                headers = {"Range": f"bytes={size}-"} if size else {}
                with session.get(form["action"], params=params, headers=headers, stream=True, timeout=60) as payload:
                    payload.raise_for_status()
                    if size and not payload.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
                        raise RuntimeError("Download server did not honor resume range")
                    with partial.open("ab") as destination:
                        for chunk in payload.iter_content(4 * 1024**2):
                            if destination.tell() + len(chunk) > OFFICE_HOME_BYTES:
                                raise RuntimeError("Archive exceeds verified size")
                            destination.write(chunk)
        if partial.stat().st_size != OFFICE_HOME_BYTES:
            raise RuntimeError("Incomplete OfficeHome download")
        with ZipFile(partial) as zipped:
            if zipped.testzip() is not None:
                raise RuntimeError("OfficeHome ZIP CRC verification failed")
        partial.replace(archive)
    if archive.stat().st_size != OFFICE_HOME_BYTES:
        raise RuntimeError("Unexpected OfficeHome archive size")
    return archive


if __name__ == "__main__":
    from dataset_paths import dataset_root

    print(download_officehome(dataset_root()))
