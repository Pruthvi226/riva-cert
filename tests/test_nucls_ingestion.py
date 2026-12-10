import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_datasets import CLASS_MAP, extract


def test_extract_keeps_original_bytes(tmp_path):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as source:
        source.writestr("release/annotation.csv", "label\ntumor\n")
    target = tmp_path / "data"
    extract(archive, target)
    assert (target / "release/annotation.csv").read_text() == "label\ntumor\n"


@pytest.mark.parametrize("member", ["../escape", "/absolute", "sub\\escape", "C:/escape"])
def test_extract_rejects_unsafe_paths(tmp_path, member):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as source:
        info = ZipInfo(member)
        # Write the literal archive member on Windows too.
        info.filename = member
        source.writestr(info, "invalid")
    target = tmp_path / "data"
    with pytest.raises(ValueError, match="Unsafe"):
        extract(archive, target)
    assert not target.exists()


def test_original_superclass_mapping():
    assert CLASS_MAP == {"tumor_any": "tumor", "nonTIL_stromal": "stromal", "sTIL": "sTIL"}
