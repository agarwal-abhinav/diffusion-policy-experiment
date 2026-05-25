#!/usr/bin/env python3
"""
Play a camera stream from a zarr dataset episode by episode.

Defaults to `overhead_camera` of `data/hardware_blocks.zarr` at ~2x real time
so 28k frames don't take 47 minutes to scrub.

Run inside the `robodiff` (or any) env with `opencv-python` + `zarr` installed.

Controls:
  SPACE       pause / resume
  N           next episode (jump to its first frame)
  P           previous episode
  R           restart current episode
  ]           speed up   (×1.25)
  [           slow down  (×1/1.25)
  J / L       step back / forward 1 frame (only useful when paused)
  G           jump to a specific episode (prompt in terminal)
  Q or ESC    quit

The HUD overlay shows: episode index, frame inside episode, global frame index,
and current FPS.
"""
import argparse
import sys
import numpy as np
import zarr
import cv2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", default="data/hardware_blocks.zarr",
                   help="Path to zarr root (default: data/hardware_blocks.zarr)")
    p.add_argument("--camera", default="overhead_camera",
                   help="Which camera array under data/ to play "
                        "(default: overhead_camera)")
    p.add_argument("--fps", type=float, default=20.0,
                   help="Initial playback frames-per-second. Source is 10 Hz "
                        "so 20 fps = 2x real time (default 20)")
    p.add_argument("--start-ep", type=int, default=0,
                   help="0-indexed episode to start playback at (default 0)")
    p.add_argument("--upscale", type=float, default=2.0,
                   help="Display upscale factor with nearest-neighbor "
                        "(default 2 → 224 → 448)")
    return p.parse_args()


def hud(img_bgr, ep_idx, n_eps, frame_in_ep, ep_len, global_idx, fps, paused):
    h, w = img_bgr.shape[:2]
    bar_h = max(30, h // 14)
    out = cv2.copyMakeBorder(img_bgr, 0, bar_h, 0, 0,
                             borderType=cv2.BORDER_CONSTANT, value=(20, 20, 20))
    text = (f"ep {ep_idx + 1}/{n_eps}  "
            f"f {frame_in_ep + 1}/{ep_len}  "
            f"({global_idx})  "
            f"fps={fps:.1f}  "
            + ("PAUSED" if paused else ""))
    cv2.putText(out, text, (8, h + bar_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45 * (w / 224),
                (240, 240, 240), 1, cv2.LINE_AA)
    # progress bar
    bar_y = h + 2
    bar_w = w - 16
    cv2.rectangle(out, (8, bar_y), (8 + bar_w, bar_y + 4),
                  (60, 60, 60), thickness=-1)
    filled = int(bar_w * (frame_in_ep + 1) / max(1, ep_len))
    cv2.rectangle(out, (8, bar_y), (8 + filled, bar_y + 4),
                  (0, 200, 0), thickness=-1)
    return out


def prompt_jump(n_eps):
    """Pause cv2 loop briefly to read an episode index from the terminal."""
    try:
        s = input(f"Jump to episode (0..{n_eps - 1}): ").strip()
        return int(s)
    except (ValueError, EOFError, KeyboardInterrupt):
        return None


def main():
    args = parse_args()

    root = zarr.open_group(args.zarr, mode="r")
    if args.camera not in root["data"]:
        print(f"Camera {args.camera!r} not found. Available:",
              [k for k in sorted(root["data"].keys()) if "camera" in k.lower()],
              file=sys.stderr)
        sys.exit(2)
    cam = root["data"][args.camera]                       # (N, H, W, 3) u8 RGB
    eps = np.asarray(root["meta/episode_ends"])
    starts = np.concatenate([[0], eps[:-1]])
    n_eps = len(eps)

    if not (0 <= args.start_ep < n_eps):
        print(f"--start-ep {args.start_ep} out of range [0, {n_eps - 1}]",
              file=sys.stderr)
        sys.exit(2)

    print(f"zarr      : {args.zarr}")
    print(f"camera    : {args.camera}  shape={tuple(cam.shape)}  dtype={cam.dtype}")
    print(f"episodes  : {n_eps}  total frames: {len(cam)}")
    print(f"  episode lengths: min={int(np.min(np.diff(np.concatenate([[0], eps]))))}, "
          f"max={int(np.max(np.diff(np.concatenate([[0], eps]))))}, "
          f"mean={float(np.mean(np.diff(np.concatenate([[0], eps])))):.1f}")
    print(f"playback  : {args.fps:.1f} fps  upscale={args.upscale}x")
    print(__doc__.split('Controls:')[1].split('The HUD')[0].rstrip())

    ep_idx = args.start_ep
    frame_in_ep = 0
    paused = False
    fps = args.fps
    win = f"zarr · {args.camera}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    while True:
        ep_start = int(starts[ep_idx])
        ep_end = int(eps[ep_idx])
        ep_len = ep_end - ep_start
        frame_in_ep = max(0, min(frame_in_ep, ep_len - 1))
        global_idx = ep_start + frame_in_ep

        # Lazy read of one frame from zarr (no preload)
        img_rgb = cam[global_idx]                          # (H, W, 3) u8
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        if args.upscale != 1.0:
            new_w = int(img_bgr.shape[1] * args.upscale)
            new_h = int(img_bgr.shape[0] * args.upscale)
            img_bgr = cv2.resize(img_bgr, (new_w, new_h),
                                 interpolation=cv2.INTER_NEAREST)

        out = hud(img_bgr, ep_idx, n_eps, frame_in_ep, ep_len,
                  global_idx, fps, paused)
        cv2.imshow(win, out)

        delay_ms = 50 if paused else max(1, int(round(1000.0 / fps)))
        key = cv2.waitKey(delay_ms) & 0xFF

        if key == 0xFF:
            # No key pressed — advance one frame if playing
            if not paused:
                frame_in_ep += 1
                if frame_in_ep >= ep_len:
                    ep_idx = (ep_idx + 1) % n_eps
                    frame_in_ep = 0
                    print(f"  -> ep {ep_idx + 1}/{n_eps} "
                          f"(len {int(eps[ep_idx] - starts[ep_idx])})")
            continue

        if key in (ord('q'), 27):           # Q / ESC
            break
        if key == ord(' '):                  # space
            paused = not paused
            continue
        if key == ord('n'):
            ep_idx = (ep_idx + 1) % n_eps
            frame_in_ep = 0
            continue
        if key == ord('p'):
            ep_idx = (ep_idx - 1) % n_eps
            frame_in_ep = 0
            continue
        if key == ord('r'):
            frame_in_ep = 0
            continue
        if key in (ord(']'),):
            fps = min(fps * 1.25, 240.0)
            continue
        if key in (ord('['),):
            fps = max(fps / 1.25, 0.5)
            continue
        if key == ord('l'):                  # forward step (paused mode)
            frame_in_ep = min(frame_in_ep + 1, ep_len - 1)
            continue
        if key == ord('j'):                  # backward step (paused mode)
            frame_in_ep = max(0, frame_in_ep - 1)
            continue
        if key == ord('g'):
            target = prompt_jump(n_eps)
            if target is not None and 0 <= target < n_eps:
                ep_idx = target
                frame_in_ep = 0
            continue
        # Any other key: behave like no-op + advance if not paused
        if not paused:
            frame_in_ep += 1
            if frame_in_ep >= ep_len:
                ep_idx = (ep_idx + 1) % n_eps
                frame_in_ep = 0

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
