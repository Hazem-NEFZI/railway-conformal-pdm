"""Download the three public datasets and verify them against the checksums in DATA.md.

Usage:  python experiments/download_data.py [--only metropt3 metropt2 cmapss]

* MetroPT-3 : UCI repository (dataset 791), zip with the CSV and the signal description.
* MetroPT2  : Zenodo record 7766691 (1.2 GB CSV).
* C-MAPSS   : NASA PCoE archive.  If the NASA bucket refuses the download (it did
              from our environment), put the 12 ``*_FD00x.txt`` files in
              ``data/raw/cmapss/`` by any route: they are checked against
              ``data/raw/cmapss/SHA256SUMS``, so their origin does not matter.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"

METROPT3_URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
METROPT3_SHA = "db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24"
METROPT2_URL = "https://zenodo.org/api/records/7766691/files/MetroPT2.csv/content"
METROPT2_SHA = "b62a95876d0d3f8d9250e62e218641125c56b01238bda42c6157fade319133f4"
CMAPSS_URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    print(f"downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)


def check(path: Path, expected: str) -> bool:
    ok = path.exists() and sha256(path) == expected
    print(f"  {'OK ' if ok else 'BAD'} {path.relative_to(ROOT)}")
    return ok


def metropt3() -> bool:
    d = RAW / "metropt3"
    csv = d / "MetroPT3(AirCompressor).csv"
    if not csv.exists():
        z = d / "metropt3.zip"
        fetch(METROPT3_URL, z)
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if name.lower().endswith((".csv", ".pdf")):
                    (d / Path(name).name).write_bytes(zf.read(name))
        z.unlink()
    return check(csv, METROPT3_SHA)


def metropt2() -> bool:
    csv = RAW / "metropt2/MetroPT2.csv"
    if not csv.exists():
        fetch(METROPT2_URL, csv)
    return check(csv, METROPT2_SHA)


def _extract_cmapss(data: bytes, dest: Path) -> None:
    """Find the C-MAPSS text files in a (possibly nested) zip archive."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            base = Path(name).name
            if base.lower().endswith(".zip"):
                _extract_cmapss(zf.read(name), dest)
            elif base.startswith(("train_FD", "test_FD", "RUL_FD")) or base == "readme.txt":
                (dest / base).write_bytes(zf.read(name))


def cmapss() -> bool:
    d = RAW / "cmapss"
    sums = dict(line.split()[::-1] for line in (d / "SHA256SUMS").read_text().splitlines() if line.strip())
    if not all((d / f).exists() for f in sums):
        try:
            z = d / "cmapss.zip"
            fetch(CMAPSS_URL, z)
            _extract_cmapss(z.read_bytes(), d)
            z.unlink()
        except Exception as e:  # noqa: BLE001
            print(f"  NASA download failed ({e}). Place the 12 files in {d} and rerun to verify them.")
    return all([check(d / f, h) for f, h in sorted(sums.items())])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=["metropt3", "metropt2", "cmapss"], default=["metropt3", "metropt2", "cmapss"])
    args = ap.parse_args()
    ok = all([{"metropt3": metropt3, "metropt2": metropt2, "cmapss": cmapss}[k]() for k in args.only])
    print("all files verified" if ok else "some files are missing or differ from the published checksums")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
