"""Check the size of each candidate download and whether it supports HTTP range reads.
Nothing is downloaded except 1 byte per URL.

Range support matters for Vimeo-90K: if the server allows range requests,
`remotezip` can pull single files out of the 33 GB zip without fetching all of it.
"""
import sys

import requests

URLS = {
    "vimeo_triplet": "http://data.csail.mit.edu/tofu/dataset/vimeo_triplet.zip",
    "davis2017_trainval_480p": "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip",
}
URLS.update(dict(a.split("=", 1) for a in sys.argv[1:]))

for name, url in URLS.items():
    try:
        r = requests.get(url, headers={"Range": "bytes=0-0", "User-Agent": "vfi-course-project"},
                         stream=True, timeout=30, allow_redirects=True)
        total = r.headers.get("Content-Range", "").split("/")[-1] or r.headers.get("Content-Length")
        size = f"{int(total) / 2**30:.2f} GiB" if total and total.isdigit() else "unknown"
        print(f"{name}: HTTP {r.status_code}, size {size}, "
              f"range_ok={r.status_code == 206}, type={r.headers.get('Content-Type')}, final_url={r.url[:90]}")
        r.close()
    except Exception as e:
        print(f"{name}: FAILED {type(e).__name__}: {e}")
