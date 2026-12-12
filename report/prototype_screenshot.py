"""Screenshot of the real Gradio prototype for the report (run from the repo root):

    python report/prototype_screenshot.py

Starts app.py's interface unchanged, pre-filled with a VALIDATION frame pair that is processed automatically on page
load, then photographs the page with headless Microsoft Edge. Output: report/figures/prototype.png
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os  # noqa: E402
os.chdir(ROOT)
import app  # noqa: E402  (loads the models and builds the interface exactly as the demo does)
from src.datasets import open_split  # noqa: E402

PORT = 7871
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUT = ROOT / "report" / "figures" / "prototype.png"

it = open_split("vimeo_val")[394]
f0, f1 = ((it[k].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for k in ("i0", "i1"))
out_img, unc_img, msg = app.frame_tab(f0, f1)              # the app's own function, run before the page is served
for comp, val in ((app.a, f0), (app.b, f1), (app.out, out_img), (app.unc, unc_img), (app.msg, msg)):
    # same steps Gradio applies to a constructor value: postprocess, serialise, move the file into the served cache
    from gradio.processing_utils import move_files_to_cache
    from gradio_client import utils as client_utils
    v = comp.postprocess(val)
    v = v.model_dump() if hasattr(v, "model_dump") else v
    comp.value = move_files_to_cache(v, comp, postprocess=True, keep_in_cache=True)
    if client_utils.is_file_obj(comp.value):
        comp.keep_in_cache.add(comp.value["path"])
app.demo.launch(server_port=PORT, prevent_thread_lock=True, quiet=True)
time.sleep(3)
tmp = OUT.with_name("_proto_full.png")
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1.5",
                "--window-size=1200,1000", "--virtual-time-budget=25000", f"--screenshot={tmp}",
                f"http://127.0.0.1:{PORT}/?__theme=light"], check=True, timeout=180)
app.demo.close()
im = Image.open(tmp)
bbox = Image.eval(im.convert("L"), lambda v: 255 - v).getbbox()        # trim empty margins
(im.crop(bbox) if bbox else im).save(OUT)
tmp.unlink()
print("saved", OUT, Image.open(OUT).size)
