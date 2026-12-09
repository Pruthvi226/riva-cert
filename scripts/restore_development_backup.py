"""Restore a private Kaggle replay checkpoint using its pinned file manifest."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile


PREFIX = "development_reproduction/"
MANIFEST = "riva_replay_manifest.json"


def restore(archive_path: Path, destination: Path, manifest_sha256: str) -> int:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new restore directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        payload = archive.read(PREFIX + MANIFEST)
        if hashlib.sha256(payload).hexdigest() != manifest_sha256:
            raise ValueError("Private backup manifest does not match the recorded digest")
        files = json.loads(payload)["files"]
        selected = [
            entry.filename.removeprefix(PREFIX)
            for entry in archive.infolist()
            if entry.filename.startswith(PREFIX) and not entry.is_dir()
        ]
        if sorted(selected) != sorted([*files, MANIFEST]):
            raise ValueError("Private backup files differ from the pinned manifest")

        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            staging = Path(temporary) / "restored"
            staging.mkdir(mode=0o700)
            for name, entry in files.items():
                relative = PurePosixPath(name)
                if (relative.is_absolute() or ".." in relative.parts or "restricted" in relative.parts
                        or name != relative.as_posix() or not relative.parts):
                    raise ValueError(f"Unexpected path in private backup: {name}")
                output = staging.joinpath(*relative.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(PREFIX + name) as source, output.open("x+b") as stream:
                    shutil.copyfileobj(source, stream)
                    size = stream.tell()
                    stream.seek(0)
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if size != entry["bytes"] or digest != entry["sha256"]:
                    raise ValueError(f"Private backup verification failed for {name}")
            (staging / MANIFEST).write_bytes(payload)
            staging.rename(destination)
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    print(f"Restored {restore(args.archive, args.destination, args.manifest_sha256)} verified files")


if __name__ == "__main__":
    main()
