"""Chunk-boundary profile of a chunked video-model output.

Measures how the frame-to-frame change depends on a frame's position inside
its generation chunk. A model that is continuous across chunks gives a flat
profile; a "pop" at each chunk boundary shows up as one position standing out.

Two measures per frame step, both on a downscaled grey copy of the video:
  diff   mean absolute grey-level difference (0-255 scale): appearance change
  flow   mean Farneback optical-flow magnitude in pixels: apparent motion

Usage:
  python chunk_boundary_profile.py output.mp4 [--chunk 8] [--boundary auto]
                                   [--skip-chunks 3] [--frames 0] [--no-flow]

The video must hold the model's native frames (no interpolation, no dropped
or duplicated frames), or positions will not line up with chunks.

--boundary is the step index modulo --chunk that crosses a chunk boundary,
where step i is the change from frame i-1 to frame i (first frame is 0).
For a stream whose first chunk is 1 + 8 frames and later chunks are 8 frames,
that is 1. "auto" picks the position with the largest mean diff and says so.

Prints a table and one JSON line. "ratio" is the boundary position's mean
divided by the median of the per-position means.

Requires: opencv-python, numpy.
"""
import argparse
import json

import cv2
import numpy as np


def measure(path, width, height, max_frames, with_flow):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    prev, diffs, flows = None, [], []
    while True:
        if max_frames and len(diffs) + 1 >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(cv2.resize(frame, (width, height)), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            diffs.append(np.abs(grey.astype(np.float32) - prev.astype(np.float32)).mean())
            if with_flow:
                flow = cv2.calcOpticalFlowFarneback(prev, grey, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                flows.append(np.linalg.norm(flow, axis=2).mean())
        prev = grey
    cap.release()
    return np.array(diffs), np.array(flows)


def by_position(values, chunk, skip_chunks):
    """Mean of values at each step position; step i is frame i-1 -> frame i."""
    step = np.arange(1, len(values) + 1)
    return [float(values[(step % chunk) == k][skip_chunks:].mean()) for k in range(chunk)]


def summarize(profile, boundary):
    typical = float(np.median(profile))
    return {
        "profile": [round(v, 4) for v in profile],
        "boundary": round(profile[boundary], 4),
        "typical": round(typical, 4),
        "ratio": round(profile[boundary] / typical, 3) if typical else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--chunk", type=int, default=8, help="frames per chunk")
    ap.add_argument("--boundary", default="auto", help="boundary step position (0..chunk-1) or auto")
    ap.add_argument("--skip-chunks", type=int, default=3, help="chunks to ignore at the start")
    ap.add_argument("--frames", type=int, default=0, help="read at most this many frames (0 = all)")
    ap.add_argument("--width", type=int, default=288)
    ap.add_argument("--height", type=int, default=162)
    ap.add_argument("--no-flow", action="store_true", help="skip optical flow (faster)")
    args = ap.parse_args()

    diffs, flows = measure(args.video, args.width, args.height, args.frames, not args.no_flow)
    if len(diffs) < args.chunk * (args.skip_chunks + 2):
        raise SystemExit("video too short for this chunk size")

    diff_profile = by_position(diffs, args.chunk, args.skip_chunks)
    if args.boundary == "auto":
        boundary = int(np.argmax(diff_profile))
        how = "auto (largest mean diff)"
    else:
        boundary = int(args.boundary) % args.chunk
        how = "given"

    out = {"video": args.video, "frames": int(len(diffs) + 1), "chunk": args.chunk,
           "boundary_position": boundary, "boundary_chosen": how,
           "diff": summarize(diff_profile, boundary)}
    if len(flows):
        out["flow"] = summarize(by_position(flows, args.chunk, args.skip_chunks), boundary)

    print(f"{args.video}: {out['frames']} frames, chunk {args.chunk}, boundary position {boundary} ({how})")
    print("position " + " ".join(f"{k:>7d}" for k in range(args.chunk)))
    for name in ("diff", "flow"):
        if name in out:
            s = out[name]
            print(f"{name:8s} " + " ".join(f"{v:7.3f}" for v in s["profile"])
                  + f"   boundary/typical = {s['ratio']}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
