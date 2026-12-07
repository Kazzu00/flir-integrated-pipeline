import csv
import hashlib
import io
import zipfile

import pytest

from flir_integrated.contracts import digest
from flir_integrated.deliveries import inspect_delivery


def test_zip_integrity_and_group_policy(tmp_path):
    data = b"synthetic image bytes for digest-only delivery audit"
    identity = hashlib.sha256(data).hexdigest()
    folder = tmp_path / "03_Sin_Ruido"
    folder.mkdir()
    for i, splits in enumerate([("train", "train"), ("train", "val")]):
        manifest = io.StringIO()
        writer = csv.DictWriter(
            manifest,
            fieldnames=[
                "occurrence_id",
                "split",
                "image_path",
                "label_available",
                "group_id",
                "content_id",
                "image_sha256",
            ],
        )
        writer.writeheader()
        archive = tmp_path / f"{i}.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for j, split in enumerate(splits):
                row = {
                    "occurrence_id": str(j),
                    "split": split,
                    "image_path": str(j),
                    "label_available": "False",
                    "group_id": "scene",
                    "content_id": identity,
                    "image_sha256": identity,
                }
                writer.writerow(row)
                z.writestr(folder.name + "/" + str(j), data)
            z.writestr(folder.name + "/memberships.csv", manifest.getvalue().encode())
        (folder / "memberships.csv").write_bytes(manifest.getvalue().encode())
        if i == 0:
            assert (
                inspect_delivery(archive, digest(archive), set())["unique_contents"]
                == 1
            )
        else:
            with pytest.raises(ValueError, match="group policy"):
                inspect_delivery(archive, digest(archive), set())
