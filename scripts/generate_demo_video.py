"""Generate a continuous-motion clip and a clean 2x-FPS reference, without PyTorch.

    python scripts/generate_demo_video.py --fps 12 --seconds 6
    python scripts/generate_demo_video.py --output videos/repair.mp4 --defects mixed

Requires Pillow and either system ffmpeg or imageio-ffmpeg (all in the app setup).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


class MotionScene:
    """Render at time t, independently of FPS, with antialiasing at 2x resolution."""

    def __init__(self, width: int, height: int, speed: float, seed: int):
        self.size = width, height
        self.w, self.h = width * 2, height * 2
        self.unit = min(self.w / 640, self.h / 360)
        self.speed = speed
        self.background = Image.new("RGB", (self.w, self.h))
        draw = ImageDraw.Draw(self.background)
        for y in range(self.h):
            f = y / max(1, self.h - 1)
            color = tuple(round(a + (b - a) * f) for a, b in zip((12, 19, 38), (26, 47, 62)))
            draw.line((0, y, self.w, y), fill=color)
        rng = random.Random(seed)
        for _ in range(65):
            x, y = rng.uniform(0, self.w), rng.uniform(self.h * .2, self.h * .85)
            r = rng.uniform(.5, 1.3) * self.unit
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(58, 80, 100))
        try:
            self.title_font = ImageFont.truetype("DejaVuSans.ttf", max(1, round(19 * self.unit)))
            self.small_font = ImageFont.truetype("DejaVuSans.ttf", max(1, round(10 * self.unit)))
        except OSError:
            self.title_font = self.small_font = ImageFont.load_default()

    def render(self, seconds: float) -> Image.Image:
        t = seconds * self.speed
        w, h, u = self.w, self.h, self.unit
        image = self.background.copy()
        draw = ImageDraw.Draw(image)
        thin = max(1, round(u))

        # A slowly scrolling grid supplies texture with trackable motion.
        gap = 36 * u
        offset = (t * 25 * u) % gap
        for k in range(-1, math.ceil(w / gap) + 1):
            x = k * gap + offset
            draw.line((x, h * .23, x, h * .89), fill=(32, 54, 72), width=thin)
        for k in range(7):
            y = h * .26 + k * h * .10
            draw.line((0, y, w, y), fill=(32, 54, 72), width=thin)

        # Rotating asymmetric blades make changes in angle easy to see.
        cx, cy, radius = w * .76, h * .48, h * .19
        draw.line((cx, cy, cx, h * .85), fill=(72, 96, 113), width=max(1, round(7 * u)))
        colors = [(255, 190, 87), (245, 139, 75), (255, 215, 132)]
        for k, color in enumerate(colors):
            angle = t * 1.1 + k * math.tau / 3
            points = []
            for r, da in [(radius * .12, -.3), (radius, -.16), (radius * .88, .18), (radius * .22, .4)]:
                points.append((cx + r * math.cos(angle + da), cy + r * math.sin(angle + da)))
            draw.polygon(points, fill=color)
        hub = radius * .13
        draw.ellipse((cx - hub, cy - hub, cx + hub, cy + hub), fill=(238, 246, 249))

        # A striped rotating tile combines translation and rotation.
        x = w * (.49 + .20 * math.cos(t * .7 + .4))
        y = h * (.43 + .19 * math.sin(t * 1.25))
        side, angle = h * .075, t * .95

        def rotated(a, b):
            return (x + a * math.cos(angle) - b * math.sin(angle),
                    y + a * math.sin(angle) + b * math.cos(angle))

        draw.polygon([rotated(a, b) for a, b in [(-side, -side), (side, -side), (side, side), (-side, side)]],
                     fill=(216, 114, 173))
        for f in [-.5, 0, .5]:
            draw.line([rotated(-side * .8, side * f), rotated(side * .8, side * f)],
                      fill=(255, 214, 237), width=max(1, round(2 * u)))

        # A bouncing, detailed ball crosses behind the foreground post.
        bx = w * (.5 + .36 * math.sin(t * .85 - 1.2))
        by = h * (.60 + .15 * math.sin(t * 1.7 + .4))
        r = h * .078
        draw.ellipse((bx - r * 1.1, h * .85, bx + r * 1.1, h * .88), fill=(10, 23, 35))
        draw.ellipse((bx - r, by - r, bx + r, by + r), fill=(59, 195, 219),
                     outline=(156, 239, 247), width=max(1, round(2 * u)))
        draw.arc((bx - r * .75, by - r * .9, bx + r * .75, by + r * .9),
                 70, 280, fill=(22, 123, 160), width=max(1, round(3 * u)))
        draw.ellipse((bx - r * .5, by - r * .6, bx - r * .1, by - r * .2), fill=(198, 251, 249))
        draw.rounded_rectangle((w * .46, h * .38, w * .495, h * .88), radius=5 * u,
                               fill=(47, 85, 91), outline=(110, 188, 165), width=max(1, round(2 * u)))
        draw.line((w * .05, h * .89, w * .95, h * .89), fill=(91, 127, 142), width=thin)

        # Static text stays out of the moving area; no changing counter to confuse VFI.
        draw.text((w * .05, h * .055), "MOTION STUDIO", fill=(231, 243, 248), font=self.title_font)
        draw.text((w * .05, h * .14), "TRANSLATION  /  ROTATION  /  OCCLUSION", fill=(132, 172, 190), font=self.small_font)
        draw.text((w * .05, h * .93), "Follow the ball, tile and spinning blades.", fill=(132, 172, 190), font=self.small_font)
        return image.resize(self.size, Image.Resampling.LANCZOS)


def glitch(image: Image.Image, rng: random.Random) -> Image.Image:
    """Corrupt central blocks so the project's centre-crop QC can see the defect."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for _ in range(18):
        x, y = rng.randrange(w // 3, 2 * w // 3), rng.randrange(h // 3, 2 * h // 3)
        bw, bh = max(4, w // 18), max(4, h // 15)
        draw.rectangle((x, y, x + bw, y + bh), fill=tuple(rng.randrange(256) for _ in range(3)))
    return image


def frames(scene, fps, count, defects, seed):
    previous = None
    rng = random.Random(seed)
    for index in range(count):
        frame = scene.render(index / fps)
        if defects.get(index) == "freeze":
            frame = previous.copy()
        elif defects.get(index) == "glitch":
            frame = glitch(frame, rng)
        previous = frame
        yield frame


def ffmpeg_executable() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError("FFmpeg not found. Install it or run: python -m pip install imageio-ffmpeg") from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode(path: Path, fps: float, size: tuple[int, int], images, exe: str) -> None:
    """Stream frames into FFmpeg and expose the final file only after successful encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as file:
        temporary = Path(file.name)
    try:
        with tempfile.TemporaryFile() as errors:
            cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(fps), "-i", "pipe:0", "-an",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(temporary)]
            process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
            try:
                for image in images:
                    process.stdin.write(image.tobytes())
            except BrokenPipeError:
                pass  # Report the encoder's diagnostic below.
            except BaseException:
                process.terminate()
                process.wait()
                raise
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError("FFmpeg failed: " + errors.read().decode(errors="replace").strip())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return number


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("videos/demo.mp4"))
    ap.add_argument("--fps", type=positive, default=12, help="Input frame rate (default: 12).")
    ap.add_argument("--seconds", "--duration", dest="seconds", type=positive, default=6, help="Clip length (default: 6 seconds).")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--speed", type=positive, default=1, help="Motion speed multiplier (default: 1).")
    ap.add_argument("--defects", choices=["none", "freeze", "glitch", "mixed"], default="none",
                    help="Insert isolated bad frames for QC/repair testing (default: none).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-reference", action="store_true", help="Skip the clean 2x-FPS reference.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing generated files.")
    args = ap.parse_args()
    if args.width < 160 or args.height < 90 or args.width % 2 or args.height % 2:
        ap.error("use even dimensions of at least 160x90")
    if args.output.suffix.lower() != ".mp4":
        ap.error("--output must end in .mp4")
    count = round(args.fps * args.seconds)
    if count < 1:
        ap.error("the requested FPS and duration must produce at least one frame")
    reference = args.output.with_name(args.output.stem + "_reference_2x.mp4")
    manifest = args.output.with_suffix(".json")
    outputs = [args.output, manifest] + ([] if args.no_reference else [reference])
    if not args.force:
        for path in outputs:
            if path.exists():
                ap.error(f"{path} already exists; choose another --output or use --force")
    defects = {}
    if args.defects != "none":
        step = max(3, round(args.fps * 1.5))
        for k, index in enumerate(range(max(1, step // 2), count - 1, step)):
            defects[index] = ("freeze" if k % 2 == 0 else "glitch") if args.defects == "mixed" else args.defects
    scene = MotionScene(args.width, args.height, args.speed, args.seed)
    try:
        exe = ffmpeg_executable()
        print(f"Rendering {count} frames at {args.fps:g} FPS ({count / args.fps:g} seconds), {args.width}x{args.height}...", flush=True)
        encode(args.output, args.fps, scene.size, frames(scene, args.fps, count, defects, args.seed), exe)
        print(f"Input:     {args.output}", flush=True)
        if not args.no_reference:
            encode(reference, args.fps * 2, scene.size, frames(scene, args.fps * 2, count * 2, {}, args.seed), exe)
            print(f"Reference: {reference} ({args.fps * 2:g} FPS, clean)", flush=True)
        manifest.write_text(json.dumps({
            "input": str(args.output), "reference": None if args.no_reference else str(reference),
            "fps": args.fps, "frame_count": count, "requested_seconds": args.seconds,
            "actual_seconds": count / args.fps, "width": args.width, "height": args.height,
            "speed": args.speed, "seed": args.seed,
            "defects": [{"frame": index, "seconds": index / args.fps, "kind": kind} for index, kind in defects.items()],
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Details:   {manifest} ({len(defects)} defective frames; frame indices start at 0)")
        if args.defects != "none" and not defects:
            print("Clip too short for isolated defects; increase --seconds.")
    except (OSError, RuntimeError) as exc:
        ap.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
