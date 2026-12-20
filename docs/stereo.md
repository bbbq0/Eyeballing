# Matching reflections across two eyes

[Quick start](../README.md) · [Single-eye baseline](separation.md)

```sh
eyepov clip.mp4 --projection rectilinear --stereo-iris -o results/paired.mp4
eyepov clip.mp4 --projection rectilinear --separate-iris -o results/single.mp4
```

Use the first run for the experimental two-eye correction. The second processes each eye independently. Both produce two synchronized views. Keep the same field of view and tracking settings when comparing them. The ordinary run without either switch remains available.

A reflection can stay fixed in iris coordinates long enough to be absorbed into a temporal background estimate. A second view can provide evidence for a feature even when it does not move. At the same time, the two pupils, iris rings and eyelids can resemble one another. Compare features with both independent inputs before drawing conclusions.

## Processing sequence

1. Run the burst engine and the [per-eye background estimator](separation.md). The new option implies `--separate-iris`. It uses the existing camera preview calibration settings. The stereo stage receives the simultaneous color observations and their single-eye estimates.
2. Normalize the two crops to 100 pixels per iris radius. Use matching orientation in camera coordinates, independent of the requested display order. Subtract the average radial profile from the matching features and reduce the influence of a strong pupil boundary.
3. Search 15 overlapping patches in both horizontal and vertical directions. Require reciprocal matches, a distinct peak and agreement from another displacement estimate. Reject near-zero displacement and patterns consistent with radial expansion of iris fibers.
4. Interpolate the local displacements and refine small regions with Lucas–Kanade optical flow. Check the round trip in each direction, local feature agreement, signal strength, distance to the iris rim and support from nearby patches. The resulting weights are heuristic. They are not probabilities.
5. In approximate linear RGB, smooth the estimated iris backgrounds to recover detail the single-eye model may have removed. Bound this candidate signal by both observations. Dampen fine texture that differs between eyes, and blend the correction according to local support. Project, stabilize and display the two views separately.

The adjustment is local. A nearer object and a distant bright line may need different alignments. The implementation estimates image displacement without inferring scene depth or exact gaze. No camera thumbnail, template, label or external image is inserted into the reflection.

## Reading the JSON

`stereo_iris.order` lists the camera crop names A and B. A is on the left in the upright recording. The output may reverse this order, which is recorded in `panel_order`.

Each entry of `stereo_iris.frames` gives the zero-based source frame and whether a correction was applied. A tracking gap or a native reference radius under 25 pixels disables matching. When matching runs, `votes` counts the retained patch correspondences. A frame needs at least two votes and at least 270 pixels above weight 0.25 in each normalized crop. A failed frame keeps the single-eye estimates.

For accepted frames, `coverage` is the area above 0.25 divided by the area of a disk of radius 85 on the normalized grid, for each eye. The medians `dx` and `dy` summarize the coarse A-to-B displacements in normalized pixels, positive right and down. A single global shift will generally give a different result from the local warp.

## Limits and tests

Small features, distant objects with little disparity, repeated patterns, similar pupil shapes, saturated reflections and occlusion can defeat the matcher. A supported patch may contain both iris texture and a reflection. A failed match gives no evidence that an object was absent. Residuals and brightness can fluctuate across frames as support changes. The two corrected outputs share information, so correlation between them cannot independently establish that a detail is real.

Run `python -m unittest discover -s tests -v`. [Stereo tests](../tests/test_stereo.py) cover a stationary chart, different scale factors, correction bounds, unrelated spoke patterns, missing targets, invalid radii, the command-line switch and a video round trip.
