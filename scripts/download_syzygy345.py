"""Download Syzygy 3-4-5 WDL tablebases (~378 MB, 145 .rtbw files)."""
from __future__ import annotations

import argparse
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

MIRRORS = [
    "https://tablebase.sesse.net/syzygy/3-4-5/",
    "http://tablebase.sesse.net/syzygy/3-4-5/",
]
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "syzygy345"
EXPECTED_RTBW = 145


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_DIR,
        help=f"output directory (default: {DEFAULT_DIR})",
    )
    args = parser.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    html = None
    mirror = None
    for candidate in MIRRORS:
        try:
            html = urllib.request.urlopen(candidate, timeout=60).read().decode(
                "utf-8", errors="ignore"
            )
            mirror = candidate
            break
        except Exception as exc:
            print(f"Failed mirror {candidate}: {exc}")
    if html is None or mirror is None:
        raise SystemExit("Could not reach any Syzygy mirror for 3-4-5 WDL files.")

    files = sorted(set(re.findall(r'href="([^"/]+\.rtbw)"', html)))
    if not files:
        raise SystemExit(f"No .rtbw files found at {mirror}")

    missing = [name for name in files if not (out_dir / name).exists()]
    print(f"Syzygy WDL source: {mirror}")
    print(f"Output: {out_dir}")
    print(f"Files: {len(files)} total, {len(missing)} to download")

    for idx, name in enumerate(missing, start=1):
        src = urllib.parse.urljoin(mirror, name)
        dst = out_dir / name
        tmp = dst.with_name(f"{name}.tmp")
        urllib.request.urlretrieve(src, tmp)
        if tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"Downloaded empty file: {name}")
        os.replace(tmp, dst)
        if idx % 25 == 0 or idx == len(missing):
            print(f"  Downloaded {idx}/{len(missing)}")

    n_rtbw = len(list(out_dir.glob("*.rtbw")))
    print(f"Done. {n_rtbw} .rtbw files in {out_dir}")
    if n_rtbw != EXPECTED_RTBW:
        print(f"WARNING: expected {EXPECTED_RTBW} .rtbw files, found {n_rtbw}")


if __name__ == "__main__":
    main()
