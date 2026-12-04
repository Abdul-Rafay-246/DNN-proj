"""Gradio demo (§9).   python app.py   -> open the printed local URL.

Tab 1 - Frame generation: two images -> generated middle frame, uncertainty heatmap, confidence, and a decision.
Tab 2 - Video: a short clip (<= 10 s, downscaled to <= 720p) -> 2x-FPS video + a per-frame decision log
        (kept / auto-repaired / flagged / not inserted) with the QC label and confidence of every input frame.
Uses the FP16 final student and the val-chosen thresholds; all logic lives in src/pipeline.py.
"""
import os
import tempfile

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import cm  # noqa: E402

from src.pipeline import System, read_video, write_video  # noqa: E402

# Model choice: the final student by default; set VFI_CKPT to use another, e.g. the faster slim model:
#   $env:VFI_CKPT = "checkpoints/final_slim_w075_s0/best.pt"; python app.py
SYS = System(os.environ.get("VFI_CKPT", "checkpoints/final_s0/best.pt"))
# per-frame uncertainties of the val set (saved by src/uncertainty_eval.py), for an interpretable confidence score
VAL_U = np.sort(np.load("results/uncertainty/vimeo_val_per_frame.npz")["u"])
MSG = {"insert": "OK: frame inserted.",
       "flag": "Inserted, but FLAGGED: higher uncertainty than 80% of validation frames. Please review.",
       "reject": "Not sure: very high uncertainty (large motion, occlusion or a scene cut). Frame NOT inserted."}


def heat(b):
    v = np.clip(b / max(np.quantile(b, 0.99), 1e-6), 0, 1)
    return (cm.magma(v)[..., :3] * 255).astype(np.uint8)


def frame_tab(img0, img1):
    if img0 is None or img1 is None:
        return None, None, "Upload two frames."
    if img0.shape != img1.shape:
        return None, None, f"The two frames must have the same size ({img0.shape[:2]} vs {img1.shape[:2]})."
    r = SYS.interpolate(img0[..., :3], img1[..., :3])
    conf = 1 - np.searchsorted(VAL_U, r["u"]) / len(VAL_U)        # share of val frames that were MORE uncertain
    return r["frame"], heat(r["b"]), (f"{MSG[r['decision']]}\nuncertainty u = {r['u']:.4f}.  Confidence score "
                                      f"{conf:.2f}: the model was less sure on {100 * conf:.0f}% of validation frames.")


def video_tab(path):
    if not path:
        return None, None, "Upload a video."
    frames, fps = read_video(path, max_side=1280, max_seconds=10)
    out, log = SYS.process(frames)
    dst = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    write_video(dst, out, 2 * fps)
    df = pd.DataFrame(log)
    acts = df["action"].astype(str)
    summary = (f"{len(frames)} input frames at {fps:.1f} fps -> {len(out)} frames at {2 * fps:.1f} fps.  "
               f"Auto-repaired: {acts.str.contains('repaired').sum()},  flagged: {acts.str.contains('FLAGGED').sum()},  "
               f"generated frames not inserted: {acts.str.contains('NOT inserted').sum()}.")
    return dst, df, summary


def explain_frame_tab(img0, img1):
    if img0 is None or img1 is None:
        return None, None, None, "Upload two frames first."
    if img0.shape != img1.shape:
        return None, None, None, "The two frames must have the same size."
    import torch
    from torchvision.utils import flow_to_image
    from src.explain_pair import explain_qc
    result = SYS.interpolate(img0[..., :3], img1[..., :3], details=True)
    flow = flow_to_image(torch.from_numpy(result["flow"][:2])).permute(1, 2, 0).numpy()
    mask = (np.clip(result["mask"], 0, 1) * 255).round().astype(np.uint8)
    overlay = None
    if SYS.qc is not None:
        crop, cam, diagnostic = explain_qc(SYS, img0[..., :3], img1[..., :3])
        overlay = (np.clip(crop / 255 * .6 + cm.jet(cam)[..., :3] * .4, 0, 1) * 255).round().astype(np.uint8)
        message = (f"QC explains the SECOND INPUT: {diagnostic['class']}, confidence {diagnostic['confidence']:.3f}. "
                   f"CAM deletion/random-control gap: {diagnostic['faithfulness_gap']:+.3f}. "
                   "A zero/negative gap does not support the localization on this example. ")
        if not diagnostic["cam_nonzero"]:
            message += "The Grad-CAM map is all zero; there is no usable localization. "
    else:
        message = "QC model is unavailable. "
    message += ("Flow shows where the midpoint samples the left image. Bright blend-mask pixels favour the left image. "
                "These maps describe model behavior; the uncertainty heatmap estimates risk and is not an attribution map.")
    return flow, mask, overlay, message


with gr.Blocks(title="Trustworthy frame generation") as demo:
    gr.Markdown("# Trustworthy video frame generation and bad-frame repair\n"
                "Student model: pruned + distilled RIFE (FP16). Every generated frame comes with an uncertainty estimate; "
                "frames the model is unsure about are flagged or not inserted.")
    with gr.Tab("Frame generation"):
        with gr.Row():
            a, b = gr.Image(label="frame 0", type="numpy"), gr.Image(label="frame 1", type="numpy")
        go = gr.Button("Generate middle frame")
        with gr.Row():
            out, unc = gr.Image(label="generated frame"), gr.Image(label="uncertainty (bright = unsure)")
        msg = gr.Textbox(label="decision")
        go.click(frame_tab, [a, b], [out, unc, msg])
        with gr.Accordion("Explain the model's behavior", open=False):
            explain_go = gr.Button("Explain this pair")
            with gr.Row():
                flow_view = gr.Image(label="midpoint to left: flow", type="numpy")
                mask_view = gr.Image(label="blend mask (bright = left)", type="numpy")
                cam_view = gr.Image(label="QC Grad-CAM on second input crop/resize", type="numpy")
            explanation = gr.Textbox(label="interpretation and diagnostic")
            explain_go.click(explain_frame_tab, [a, b], [flow_view, mask_view, cam_view, explanation])
    with gr.Tab("Video"):
        vin = gr.Video(label="input clip (first 10 s used, downscaled to <= 720p)")
        go2 = gr.Button("Process")
        vout = gr.Video(label="2x frame rate output")
        summ = gr.Textbox(label="summary")
        table = gr.Dataframe(label="per-frame decision log")
        go2.click(video_tab, [vin], [vout, table, summ])

if __name__ == "__main__":
    demo.launch()
