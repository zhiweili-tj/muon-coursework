"""Fetch the eight published IDX archives listed in the coursework input manifest."""
import csv
import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {
    "mnist": "preparation/supplement_plan_20261115/data/mnist",
    "fashion": "preparation/coursework_completion_20261112/data",
}


def verify(path, row):
    if path.stat().st_size != int(row["bytes"]) or hashlib.md5(path.read_bytes()).hexdigest() != row["md5"]:
        raise ValueError(f"File does not match the published input: {path}")


def main():
    with (ROOT / "results/image_boundary_inputs.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            folder = ROOT / FOLDERS[row["dataset"]]
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / row["filename"]
            if target.exists():
                verify(target, row)
            else:
                with NamedTemporaryFile(dir=folder) as downloaded:
                    subprocess.run(["curl", "-fsSL", "--retry", "2", "--output", downloaded.name, row["url"]],
                                   check=True)
                    temp = Path(downloaded.name)
                    verify(temp, row)
                    try:
                        os.link(temp, target)
                    except FileExistsError:
                        verify(target, row)
            print(f"Verified {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
