# Processing guide

[Quick start](../README.md) · [Validation](validation.md)

Run `eyepov --help` or `python -m eyepov --help` in the installed environment. For a source-only setup, install `requirements.txt` and use the latter command from the repository root. Use a PyAV build with the libx264 encoder and the headless contrib build of OpenCV with its Haar cascades.

## Outputs and orientation

The default destination is `results/auto/` under the working directory. The Windows launcher switches to the project root. Repeated runs choose a fresh numbered stem. An explicit `-o path/to/output.mp4` can replace an earlier render and its sidecars. Keep the input and output separate.

* The MP4 contains the two synchronized views. A dimmed frame is flagged when tracking fails. Use the source thumbnails and the detection image to catch false matches.
* The JPG shows green iris circles on the first acquired frame.
* The JSON lists tracking counts, measured iris radii, timing, panel order and calibration decisions. A is image-left in the upright input, B is image-right. The usual output shows B on the left. The `--mirrored` switch reverses that mapping.

The program keeps the eye crops for each frame in memory. For long recordings, use consecutive ranges. Tracking and calibration restart at each range.

## Straightening lines

```sh
eyepov closeup.mov --projection rectilinear --fov 110
```

Rectilinear mode models a pinhole camera with a default horizontal field of 110°. Keep the field below 180°. Increasing it stretches the edges. The default wide fisheye view covers 200°. Real eyes differ from the spherical model, so some curvature may remain.

If you have a known straight edge, adjust `--offset-left` and `--offset-right` separately and compare the same edge across several frames. In rectilinear mode the virtual camera rotates back toward the tracked iris center after the offset. Offsets are fractions of an iris radius and depend on the recording.

## Options

| Option | Effect |
|---|---|
| `--range 144:216` | Process input frames 144 through 215, zero-based. The end is exclusive. |
| `--calibration off` | Skip preview search and use the default filter throughout. |
| [`--gaze`](gaze.md#add-gaze-to-a-video) | Optionally draw estimated gaze on each eye panel and record per-frame rays, positions and reasons for missing markers. Requires MediaPipe and local calibration. |
| `--gaze-model TASK`, `--gaze-calibration JSON` | Set the Face Landmarker bundle and gaze regression weights. Both flags require `--gaze`. They are separate from preview sharpening. |
| [`--separate-iris`](separation.md) | Estimate and subtract the iris background independently in each eye. Burst only, off by default. |
| [`--stereo-iris`](stereo.md) | Include single-eye subtraction and locally match simultaneous reflections across both eyes. Burst only, off by default. |
| `--engine classic` | Use the previous dense fusion, Richardson–Lucy, non-local means and two-speed display smoothing. |
| `--repeat-frames` | Encode four copies at quarter speed for players that require the original 30 fps. The default changes the playback rate and preserves all exposures. |
| `--scale 2` | Fuse on a denser grid. Default burst uses 1, classic uses 3. New samples do not guarantee more optical resolution. |
| `--workers 6` | Parallel CPU threads. The automatic choice caps at eight. |
| `--window 6` | Short fusion radius. Burst samples up to four distances each way. |
| `--no-smooth` | Disable long-range fusion and the display smoothing pass. For a single source frame also set `--window 0`. |
| `--smooth-fast 4 --smooth-slow 15 --smooth-window 30` | Smoothing time constants and maximum reach in frames. |
| `--sharpen 0 --denoise 0` | Disable positive sharpening and spatial denoising. Disable calibration as well to prevent an adaptive smoothing choice. |
| `--median 0.5` | Blend in the nearest-three median in burst mode, up to seven samples in classic mode. |
| `--contrast 0.65 --detail 0.4 --saturation 1.2` | Regional contrast, fine contrast and relative saturation for display. A saturation of 0 displays grayscale. |
| `--full-iris` | Fit the tracked iris into a circular fisheye view. Leave `--fov`, `--reach`, `--shape rect` and `--projection rectilinear` unset. |
| `--shape circle` | Limit the visible field to a 140° disc. The default rectangular 200° view includes approximate edges beyond the cornea. |
| `--fov 160 --reach 1.2` | Horizontal field of view in degrees and maximum sampling radius in iris radii. |
| `--eyes X1,Y1,X2,Y2` | Supply pupil centers in upright source pixels if automatic location fails. |
| `--mirrored` | Use for files saved mirrored. Changes display orientation and panel order. The preview detector tests both parities independently. |
| `--offset-left DX,DY`, `--offset-right DX,DY` | Adjust the sphere center in iris radii. |
| `--closeup-left X,Y`, `--closeup-right X,Y`, `--closeup-fov 40` | Optional closeups in angular coordinates relative to the display center. |
| `--per-eye --stills 60` | Also write individual panel videos and a PNG every 60 source frames. |
| `--unsmoothed` | Request the extra pre-smoothing export. This selects classic mode. |
| `--deconv`, `--deconv-kernel FILE.npz`, `--deconv-iter 10` | Classic mode with a previously measured kernel. The bundled kernel came from one clip. |

## Reconstruction

1. Locate both eyes and fit the lateral iris boundaries. If initial detection fails, retry over the first second. Track each eye by template matching and refit its iris on the upright source pixels. Mark failed fits and blinks. Burst mode never fuses across a rejected frame.
2. Search a small preview of the upright input inside each raw, radius-normalized eye. Compare both horizontal orientations, size, rotation, position and earlier frames. A selfie preview may already be mirrored and the cornea adds a second reversal. UI overlays, digital zoom, exposure, preview latency and phone motion make this an imperfect reference.
3. Calibrate up to eight disjoint windows per run, targeting roughly 2.5 seconds each. Estimate orientation and delay on earlier frames. Reserve a later block with a gap covering the largest tested delay. Check the chosen orientation against re-aligned horizontally and vertically flipped controls. Reject inconsistent orientations between eyes. A flat delay curve is recorded as unresolved.
4. Fit a bounded high-pass or smoothing correction to the reflected screen using luminance correlation. Compare the proposed filter with the raw and default-filtered crops on later samples. Check chroma separately with a bounded gain and relative squared error. A weak color match keeps the gain at one. Only the parameters enter reconstruction. No screen or facial pixels are copied from the preview. Fade between adjoining filter settings over several frames.
5. Fuse original eye crops using band-pass optical flow, local residuals, source sharpness and time distance. Apply the chosen filter. If requested, estimate the iris background and apply two-eye correction in the tracked crop coordinates. Reuse the spherical mirror sampling grid across frames and smooth the small projected views with motion compensation. Grade at a working resolution matched to the iris, then resize for display.
6. Encode H.264 and save a JSON report. Each window's `validation_ncc`, `default_ncc` and `corrected_ncc` refer to rectified, native preview samples before display processing.

## Limits

The model uses a 7.8 mm spherical cornea and a 5.8 mm limbus radius. The iris may be tilted or partly occluded. Past the limbus, the stretched edges can contain eyelid, sclera and lashes. Bright lamps may clip. Stabilization, sharpening and color correction can accentuate iris texture and compression artifacts. Do not treat new-looking texture as verified lettering or recovered markings.

The automatic detector assumes an upright preview of roughly the recorded aspect ratio near the center of the eye. A rear camera, other screen content, a very small iris, fast movement, a different crop, a blink or weak evidence can leave the default filter active. The player rate and lag search use the average frame rate of the source. Strongly variable frame rates may have timing error.

## Keeping peripheral reflections

A narrow projection can exclude an object that remains visible in the camera image. Check the original detection circles first. The radius runs to the outer iris boundary where the iris meets the white of the eye. The smaller black pupil is an unreliable scale reference.

```sh
eyepov closeup.mov --full-iris -o overview.mp4
```

This optional view uses a common field of view for both eyes. The spherical mirror model maps one iris radius to about 96° from the center, so a centered disc spans about 192°. With offsets, the field expands to include the more distant rim. Offsets over roughly 0.34 iris radii put part of that rim beyond the model. The video softens the outer edge. Missing source pixels, occlusions and incorrect tracking still limit what can be shown.

For a single photograph, supply a center and radius in the original frame. Both functions below return a view and a boolean validity mask. The output reverses the reflection by default. Set `mirrored=True` for a source already reversed.

```python
from eyepov.project import Projector, full_iris_fov, project_region

def inspect_reflection(frame, center, radius, target_mask):
    overview = Projector(full_iris_fov(), size=960, reach=1.0)
    full, valid = overview.render_frame(frame, center, radius)
    detail, supported = project_region(frame, center, radius, target_mask)
    return full, valid, detail, supported
```

Use a 2D mask the size of the input frame. Mark the object in the original camera coordinates. The close-up rotates a virtual pinhole camera toward the region and fits all its marked points with a margin. If the region extends outside the iris or crosses the perspective horizon, inspect the overview and the input circle. A wider projection preserves visible information. It cannot recover clipped highlights or see through lids and lashes.

## Optional outer iris check

```sh
eyepov closeup.mov --outer-iris --full-iris -o overview.mp4
```

Use `--outer-iris` when the initial detection appears to follow a dark pupil inside a much larger iris. It runs an additional boundary search on the first acquired frame, before the program allocates tracking crops. The search considers the brightening from the colored iris into the surrounding white of the eye. It requires evidence on both sides, a substantial radius change, agreement with the local tracker and room for the new tracking template. The JSON report lists each initial circle, candidate, and decision under `outer_iris`. The flag is independent of `--full-iris`, which controls framing.

Reflections, shadows and eyelids can resemble an iris edge. Check the detection JPG even after a successful fit. The new check uses the existing eye locations and scale estimates. An incorrect starting location can still prevent recovery.

For a single close-up, the Python API also supports a partial rim when a long arc is visible but the opposite side is outside the source frame.

```python
from eyepov.outer import fit_outer_iris
from eyepov.project import Projector, full_iris_fov

def inspect_boundary(rgb, rough_center, rough_radius):
    fit = fit_outer_iris(rgb, *rough_center, rough_radius)
    x, y, radius = fit.circle
    projector = Projector(full_iris_fov(), size=960, reach=1.0)
    image, valid = projector.render_frame(rgb, (x, y), radius)
    return image, valid, fit
```

Supply an RGB uint8 image with coordinates in native pixels. A status of `bilateral` means two sides of one iris support the fit. A status of `partial` means the opposite boundary is inferred and requires inspection. A status of `kept` means the input circle was retained. Set `allow_partial=False` to reject one-sided evidence. The video path always rejects partial fits.
