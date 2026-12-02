# Chunk-boundary measurements for JoyAI-Video-Edit issue #36

Scripts and clips behind our comments on
[issue #36](https://github.com/jd-opensource/JoyAI-Video-Edit/issues/36).

## Contents

- `chunk_boundary_profile.py`: takes any output video of native frames and
  reports the frame-to-frame change at each position inside the 8-frame chunk,
  as grey-level difference and as optical-flow magnitude. Needs only
  `opencv-python` and `numpy`.
- `history_renoise.py`: the re-noising we apply to a finished chunk's latent
  before its KV is stored as history. Needs only `torch`.
- `clips/`: 20 s cuts (seconds 40-60) of four offline replays, plus the same
  20 s of the input video. Native 12 fps frames, 1152x648, no interpolation.

## Replay setup

Checkpoint `0811`, 1152x648, 2 denoising steps, FP8, 12 fps in 8-frame chunks
(first chunk 1 + 8 frames), fixed seed. The input is a slowly moving abstract
pattern, with every second frame of the 24 fps input used. Prompt:

> Transform the input video into a portrait of a golden retriever sitting
> calmly in the center of the frame, its soft golden fur rendered in fine
> natural detail, with the moving abstract patterns of the input forming the
> background.

The scene is nearly still (typical flow is about 0.03 px per frame at 288x162),
so these numbers describe the pop at the boundary against a quiet picture.
They say little about scenes with strong motion.

## Results

`python chunk_boundary_profile.py <video>`, on the full 240 s replays (2,873
frames each). "Boundary" is the mean change on the step that crosses a chunk
boundary, "typical" is the median of the eight per-position means, and the
ratio is boundary / typical.

| Replay | History the chunk attends to | Diff boundary | Diff typical | Diff ratio | Flow ratio |
|---|---|---|---|---|---|
| baseline (run 1) | sink + previous chunk | 3.13 | 1.21 | 2.60 | 1.67 |
| baseline (run 2) | sink + previous chunk | 2.75 | 1.09 | 2.53 | 1.82 |
| sink only | sink | 9.95 | 2.05 | 4.85 | 7.42 |
| no KV history | none | 17.73 | 2.84 | 6.24 | 11.83 |
| previous chunk re-noised, full latent, sigma 0.20 | sink + previous chunk | 4.44 | 1.61 | 2.76 | 2.64 |
| previous chunk re-noised, fine detail, sigma 0.20 | sink + previous chunk | 1.84 | 0.81 | 2.27 | 2.07 |
| previous chunk re-noised, fine detail, sigma 0.30 | sink + previous chunk | 2.90 | 1.70 | 1.71 | 1.79 |

A second, 15-minute replay of fine detail at sigma 0.20 gave a diff ratio of
2.29 and a flow ratio of 2.03.

The 20 s clips give nearly the same ratios as the full runs for the baseline
(2.56), sink only (4.79) and no KV history (6.28). The fine-detail clip reads
2.55 against 2.27 for its full run, so 20 s is too short to separate arms that
are close.

### Per-position profiles (diff)

Step position 1 is the step that crosses the boundary.

| Replay | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| baseline (run 1) | 1.25 | 3.13 | 1.22 | 1.04 | 1.33 | 0.96 | 1.03 | 1.20 |
| sink only | 1.47 | 9.95 | 4.48 | 2.68 | 2.39 | 1.72 | 1.49 | 1.43 |
| no KV history | 1.81 | 17.73 | 6.77 | 3.79 | 3.31 | 2.37 | 2.01 | 1.84 |
| fine detail, sigma 0.20 | 0.73 | 1.84 | 1.17 | 0.89 | 0.96 | 0.67 | 0.64 | 0.63 |

With less history, the change does not stop at the boundary step: it decays
over the next three or four frames.

## What this does and does not show

- The previous chunk's KV carries most of the continuity. Removing it roughly
  doubles the diff ratio, and removing the sink as well raises it further.
- Fine-detail re-noising at sigma 0.20 lowers the boundary step in absolute
  terms (2.75 to 1.84), but the picture as a whole also changes less, so the
  ratio only moves from about 2.5 to 2.3, and the flow ratio does not improve.
  Its clear effect in our runs is on the detail that builds up over minutes,
  not on the boundary.
- Each arm is one replay of one scene with one seed. We have not measured
  run-to-run noise beyond the two baseline runs (2.60 and 2.53).
