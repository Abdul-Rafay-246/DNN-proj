"""Download everything the project needs (about 3.2 GiB in total). Safe to re-run: finished parts are skipped.

    python scripts/download_data.py            # all
    python scripts/download_data.py davis      # one part: davis | snufilm | rife

Each source goes into its own folder under data/raw/:
  data/raw/davis/        DAVIS-2017 trainval 480p zip, then extracted  (training data, fallback #2 of the plan)
  data/raw/snufilm/      only the frames used by the 4 official SNU-FILM triplet lists,
                         pulled out of the 19.9 GiB remote zip with HTTP range reads (remotezip)
  data/raw/rife/         Practical-RIFE v4.26 weights zip from the author's Hugging Face repo
"""
import sys
import zipfile
from pathlib import Path

import requests
from remotezip import RemoteZip
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

DAVIS_URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
SNU_ZIP_URL = "https://www.dropbox.com/s/32wpcpt5izkhoh8/snufilm-test.zip?dl=1"
SNU_LISTS_URL = "https://www.dropbox.com/s/2zmnzsquv5ounvq/eval_modes.zip?dl=1"
RIFE_REPO, RIFE_FILE = "hzwer/RIFE", "RIFEv4.26_0921.zip"


def http_download(url: str, dst: Path) -> None:
    """Stream a file to disk with a progress bar. Resumes a partial download if the server allows it."""
    if dst.exists() and dst.with_suffix(".done").exists():
        print(f"skip {dst.name} (already downloaded)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = dst.stat().st_size if dst.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        mode = "ab" if r.status_code == 206 else "wb"
        total = int(r.headers.get("Content-Length", 0)) + (have if mode == "ab" else 0)
        with open(dst, mode) as f, tqdm(total=total, initial=have if mode == "ab" else 0,
                                        unit="B", unit_scale=True, desc=dst.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    zipfile.ZipFile(dst).testzip()          # raises if the archive is corrupt
    dst.with_suffix(".done").touch()


def safe_extract(zf: zipfile.ZipFile, out: Path) -> None:
    """Extract, refusing any member that would land outside `out` (zip-slip guard)."""
    out = out.resolve()
    for m in zf.infolist():
        target = (out / m.filename).resolve()
        if not str(target).startswith(str(out)):
            raise RuntimeError(f"unsafe path in zip: {m.filename}")
    zf.extractall(out)


def get_davis() -> None:
    d = RAW / "davis"
    z = d / "DAVIS-2017-trainval-480p.zip"
    http_download(DAVIS_URL, z)
    if not (d / "DAVIS").exists():
        print("extracting DAVIS ...")
        safe_extract(zipfile.ZipFile(z), d)
    n = len(list((d / "DAVIS" / "JPEGImages" / "480p").iterdir()))
    print(f"DAVIS ok: {n} sequences")


def snu_zip_name(list_path: str) -> str:
    """List entries say data/SNU-FILM/test/GOPRO_test/...; the zip stores test/GOPRO_test_/..."""
    p = list_path[list_path.index("test/"):]
    return p.replace("test/GOPRO_test/", "test/GOPRO_test_/")


def get_snufilm() -> None:
    d = RAW / "snufilm"
    lists = d / "eval_modes.zip"
    http_download(SNU_LISTS_URL, lists)
    safe_extract(zipfile.ZipFile(lists), d)
    need = set()
    for mode in ["easy", "medium", "hard", "extreme"]:
        for line in (d / f"test-{mode}.txt").read_text().splitlines():
            need.update(snu_zip_name(p) for p in line.split())
    todo = sorted(p for p in need if not (d / p).exists())
    print(f"SNU-FILM: {len(need)} frames needed, {len(todo)} still to fetch")
    if todo:
        with RemoteZip(SNU_ZIP_URL) as rz:
            names = set(rz.namelist())
            missing = [p for p in todo if p not in names]
            if missing:
                raise RuntimeError(f"{len(missing)} listed frames not in zip, e.g. {missing[:3]}")
            for p in tqdm(todo, desc="snufilm frames"):
                rz.extract(p, d)      # each call = one small HTTP range request
    print("SNU-FILM ok")


def get_rife() -> None:
    from huggingface_hub import hf_hub_download
    d = RAW / "rife"
    d.mkdir(parents=True, exist_ok=True)
    p = Path(hf_hub_download(RIFE_REPO, RIFE_FILE, local_dir=d))
    safe_extract(zipfile.ZipFile(p), d / "extracted")
    print("RIFE ok:", [str(x.relative_to(d)) for x in (d / "extracted").rglob("*") if x.is_file()])


if __name__ == "__main__":
    parts = sys.argv[1:] or ["rife", "davis", "snufilm"]
    for part in parts:
        {"davis": get_davis, "snufilm": get_snufilm, "rife": get_rife}[part]()
