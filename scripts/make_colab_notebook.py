"""Generate notebooks/vimeo_subset_colab.ipynb. The integrity check inside it is copied verbatim from
scripts/check_vimeo.py, so Colab and the laptop run exactly the same check."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
check_src = (ROOT / "scripts" / "check_vimeo.py").read_text(encoding="utf-8")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


cells = [
    md("""
# Vimeo-90K triplet: download, check, subset to Google Drive (AI341 project)

What this does:
1. downloads the **official** `vimeo_triplet.zip` (~33 GB) from MIT CSAIL to the Colab disk;
2. runs the integrity check (same code as `scripts/check_vimeo.py` in our repo);
3. builds a subset: **all 3,782 test triplets + 15,000 train triplets** (random, seed 0). It keeps the official
   folder structure `vimeo_triplet/sequences/xxxxx/xxxx/im1-3.png` and **both full official list files**, and adds
   `tri_trainlist_subset.txt`, listing the 15,000 chosen train IDs;
4. checks the subset again and copies `vimeo_triplet_subset.zip` (~8-9 GB) plus the check reports to Google Drive.

Needs about 45 GB of free Colab disk and about 9 GB free on Google Drive. Runtime: CPU is enough (no GPU needed).
Citation: Xue, Chen, Wu, Wei, Freeman, *Video Enhancement with Task-Oriented Flow*, IJCV 2019.
"""),
    code("""
from google.colab import drive
drive.mount('/content/drive')
OUT_DIR = '/content/drive/MyDrive/vimeo90k'   # change if you like
import os, shutil; os.makedirs(OUT_DIR, exist_ok=True)
print('Colab disk free (GB):', shutil.disk_usage('/content').free / 2**30)
"""),
    md("## 1. Download the official zip (resumable: re-run the cell if it stops)"),
    code("""
URL = 'http://data.csail.mit.edu/tofu/dataset/vimeo_triplet.zip'
!curl -sI -r 0-0 $URL | head -5
!wget -c --progress=dot:giga $URL -O /content/vimeo_triplet.zip
!ls -la /content/vimeo_triplet.zip
"""),
    md("""
If the first line above says **403 Forbidden**, the server blocks Colab too. Stop here and tell us, because the
mirror route (step 2 of the plan) is then needed.
"""),
    md("## 2. Integrity check on the full official zip (code identical to scripts/check_vimeo.py)"),
    code("%%writefile /content/check_vimeo.py\n" + check_src),
    code("""
!python /content/check_vimeo.py /content/vimeo_triplet.zip --out /content/vimeo_integrity_full.txt
"""),
    md("## 3. Build the subset zip (test list + 15,000 random train triplets, seed 0)"),
    code("""
import random, zipfile
SEED, N_TRAIN = 0, 15000
src = zipfile.ZipFile('/content/vimeo_triplet.zip')
lst = next(n for n in src.namelist() if n.endswith('tri_trainlist.txt'))
prefix = lst[:-len('tri_trainlist.txt')]                     # e.g. 'vimeo_triplet/'
read_list = lambda n: [l.strip() for l in src.read(prefix + n).decode().splitlines() if l.strip()]
train, test = read_list('tri_trainlist.txt'), read_list('tri_testlist.txt')
rng = random.Random(SEED)
subset = sorted(rng.sample(train, N_TRAIN))
print(len(train), len(test), len(subset), subset[:3])

out_path = '/content/vimeo_triplet_subset.zip'
with zipfile.ZipFile(out_path, 'w', compression=zipfile.ZIP_STORED) as out:     # PNGs are already compressed
    for n in ('tri_trainlist.txt', 'tri_testlist.txt', 'readme.txt'):
        if prefix + n in src.namelist():
            out.writestr('vimeo_triplet/' + n, src.read(prefix + n))
    out.writestr('vimeo_triplet/tri_trainlist_subset.txt', '\\n'.join(subset) + '\\n')
    out.writestr('vimeo_triplet/SUBSET_README.txt',
                 f'Subset of the official Vimeo-90K triplet zip ({URL}).\\n'
                 f'All {len(test)} test triplets + {N_TRAIN} train triplets sampled with random.Random({SEED}).sample.\\n'
                 'Official list files are unchanged; tri_trainlist_subset.txt lists the included train IDs.\\n')
    ids = subset + test
    for k, tid in enumerate(ids):
        for im in ('im1.png', 'im2.png', 'im3.png'):
            out.writestr(f'vimeo_triplet/sequences/{tid}/{im}', src.read(f'{prefix}sequences/{tid}/{im}'))
        if k % 2000 == 0: print(k, '/', len(ids), flush=True)
print('subset zip GB:', os.path.getsize(out_path) / 2**30)
"""),
    md("## 4. Check the subset, then copy it and the reports to Drive"),
    code("""
!python /content/check_vimeo.py /content/vimeo_triplet_subset.zip --subset --out /content/vimeo_integrity_subset.txt
!cp /content/vimeo_triplet_subset.zip /content/vimeo_integrity_full.txt /content/vimeo_integrity_subset.txt "$OUT_DIR"/
!sha256sum /content/vimeo_triplet_subset.zip | tee "$OUT_DIR"/vimeo_triplet_subset.zip.sha256
!ls -la "$OUT_DIR"
"""),
    md("""
Done. Download `vimeo_triplet_subset.zip`, its `.sha256` and both integrity reports from Drive into
`vfi_project/data/raw/vimeo/` on the laptop. Then run (the laptop re-checks the zip before using it):

```
python scripts/check_vimeo.py data/raw/vimeo/vimeo_triplet_subset.zip --subset
```
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "vimeo_subset_colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
