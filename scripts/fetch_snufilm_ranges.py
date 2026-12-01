"""Fast SNU-FILM fetch: download the needed frames in a few large HTTP range requests.

Why: the per-frame approach (remotezip.extract) cost ~4.7 s per frame. Each request first goes
through a ~4 s Dropbox redirect, and the bandwidth itself is ~4.7 MB/s. So we:
  1. read the zip's central directory (where every file sits inside the 19.9 GiB zip),
  2. sort the needed frames by position and merge neighbours into chunks. A gap smaller than
     MAX_GAP is downloaded and thrown away, because that is cheaper than another 4 s request,
  3. download each chunk with one Range request, cut the frames out, decompress them and check the CRC.

    python scripts/fetch_snufilm_ranges.py --dry-run   # only print the plan
    python scripts/fetch_snufilm_ranges.py
"""
import argparse
import struct
import sys
import time
import zlib
from pathlib import Path

import requests
from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import SNU_ZIP_URL, RAW, snu_zip_name  # noqa: E402

D = RAW / "snufilm"
MAX_GAP = 16 * 2**20        # bytes; below ~19 MB (= 4 s x 4.7 MB/s) fetching the gap is cheaper than a new request
MAX_CHUNK = 192 * 2**20     # keep chunks moderate so one failure costs little
SLACK = 64 * 1024           # local headers can have a longer "extra" field than the central directory says


def plan_chunks(infos):
    infos = sorted(infos, key=lambda i: i.header_offset)
    chunks, cur = [], []
    for i in infos:
        end = i.header_offset + 30 + len(i.filename.encode()) + len(i.extra) + i.compress_size + SLACK
        if cur and (i.header_offset - cur_end > MAX_GAP or end - cur[0].header_offset > MAX_CHUNK):
            chunks.append((cur, cur_end))
            cur = []
        if not cur:
            cur_end = end
        cur.append(i)
        cur_end = max(cur_end, end)
    if cur:
        chunks.append((cur, cur_end))
    return chunks


def extract_from_buffer(buf: bytes, base: int, info) -> bytes:
    off = info.header_offset - base
    sig, = struct.unpack_from("<I", buf, off)
    assert sig == 0x04034B50, f"bad local header for {info.filename}"
    n_name, n_extra = struct.unpack_from("<HH", buf, off + 26)
    start = off + 30 + n_name + n_extra
    raw = buf[start:start + info.compress_size]
    if info.compress_type == 0:
        data = raw
    elif info.compress_type == 8:
        data = zlib.decompressobj(-15).decompress(raw)
    else:
        raise ValueError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise ValueError(f"CRC mismatch for {info.filename}")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    need = set()
    for mode in ["easy", "medium", "hard", "extreme"]:
        for line in (D / f"test-{mode}.txt").read_text().splitlines():
            need.update(snu_zip_name(p) for p in line.split())
    with RemoteZip(SNU_ZIP_URL) as rz:
        by_name = {i.filename: i for i in rz.infolist()}
    def ok_on_disk(p):  # exists AND matches the zip's CRC (an interrupted earlier run can leave a truncated file)
        f = D / p
        return f.exists() and zlib.crc32(f.read_bytes()) & 0xFFFFFFFF == by_name[p].CRC
    todo = [by_name[p] for p in sorted(need) if not ok_on_disk(p)]
    chunks = plan_chunks(todo)
    total = sum(end - c[0].header_offset for c, end in chunks)
    useful = sum(i.compress_size for i in todo)
    print(f"{len(need)} frames needed, {len(todo)} to fetch, {len(chunks)} requests, "
          f"{total / 2**30:.2f} GiB to download ({useful / 2**30:.2f} GiB useful), "
          f"est. {len(chunks) * 4 / 60 + total / 4.7 / 2**20 / 60:.0f} min at 4.7 MB/s")
    if args.dry_run:
        return
    s = requests.Session()
    t0, done_bytes = time.time(), 0
    for k, (infos, end) in enumerate(chunks, 1):
        start = infos[0].header_offset
        for attempt in range(3):
            try:
                r = s.get(SNU_ZIP_URL, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
                if r.status_code != 206:
                    raise IOError(f"HTTP {r.status_code}")
                buf = r.content
                break
            except Exception as e:
                print(f"  chunk {k} attempt {attempt + 1} failed: {e}")
                time.sleep(5)
        else:
            raise RuntimeError(f"chunk {k} failed 3 times; re-run to resume")
        for i in infos:
            out = D / i.filename
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".part")
            tmp.write_bytes(extract_from_buffer(buf, start, i))
            tmp.replace(out)
        done_bytes += len(buf)
        el = time.time() - t0
        print(f"chunk {k}/{len(chunks)}: {len(infos)} frames, {len(buf) / 2**20:.0f} MB | "
              f"{done_bytes / 2**30:.2f}/{total / 2**30:.2f} GiB, {done_bytes / el / 2**20:.1f} MB/s, "
              f"{el / 60:.1f} min", flush=True)
    missing = [p for p in need if not ok_on_disk(p)]
    print("SNU-FILM complete" if not missing else f"STILL MISSING {len(missing)}")


if __name__ == "__main__":
    main()
