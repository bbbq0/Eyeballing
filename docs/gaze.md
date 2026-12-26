# Estimating gaze in a corneal reflection

[Quick start](../README.md) · [How gaze works in 36 seconds](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/How-gaze-works.mp4) · [Watch the half-speed comparison](https://github.com/bbbq0/Eyeballing/releases/download/intro-v3/Gaze-comparison.mp4)

An iris viewed at an angle looks like an ellipse. Two different eye directions can produce the same outline. Head orientation and the position of the iris between the eye corners can help choose between them. A person can also turn their eyes independently of their head.

![The original portrait and both eye reflections, with the lens estimate and the head-and-corner estimate on identical frames.](media/gaze.jpg)

White marks the estimated direction, mint outlines the phone preview and amber traces the pack. Each angle measures the distance from the estimate to an object's center. A smaller angle means a closer match.

In this recording, both estimates and both object outlines were available for **64 eye observations across 57 of 365 frames** using direct pack fits. The new estimate fell inside the preview 61 times and inside the pack outline zero times. Even pointing straight at the camera favored the phone center in all 64 observations. The actual fixation was unknown. The clip illustrates how to compare estimates but cannot establish which method is more accurate.

## Add gaze to a video

The normal command leaves the reflections unobstructed. Add `--gaze` to draw a mint ring on each available eye panel and save per-frame estimates in the accompanying JSON. Ring size is for visibility. It does not represent an angular error bound.

### Setup for a fresh checkout

Use a separate virtual environment for gaze. The core project uses headless OpenCV, while MediaPipe can install the desktop OpenCV package. Both provide the same `cv2` module. The commands below use just the desktop contrib build in the gaze environment.

From the repository root on Windows, run the following in PowerShell.

```powershell
python -m venv .venv-gaze
.\.venv-gaze\Scripts\python.exe -m pip install "numpy>=1.26" "av>=12" "opencv-contrib-python>=4.9" mediapipe
.\.venv-gaze\Scripts\Activate.ps1
```

On macOS or Linux, use the following commands.

```sh
python3 -m venv .venv-gaze
.venv-gaze/bin/python -m pip install "numpy>=1.26" "av>=12" "opencv-contrib-python>=4.9" mediapipe
. .venv-gaze/bin/activate
```

Provide a [MediaPipe Face Landmarker task bundle](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and a [calibration JSON](#using-a-separate-calibration) fitted from your own labeled data. Neither file ships with the repository. Run from the checkout in the activated environment.

```sh
python -m eyepov selfie.mov --gaze --gaze-model face_landmarker.task --gaze-calibration fit.json -o results/gaze.mp4
```

On Windows, put both files beside [ReflectGaze.cmd](../ReflectGaze.cmd) with the names above and drag a video onto the launcher. It looks for `.venv-gaze` first, then `.venv`. The launcher uses a new output name under `results/auto` if the same video has already been processed.

Use `--mirrored` only for a recording saved as a mirror image. A phone display inside the reflection may itself be mirrored. The program reads its inputs locally and does not download models.

For existing research setups, the CLI defaults to `results/gaze/pose/wide/face_landmarker.task` and `results/gaze/pose/benchmark/calibration.json` relative to the working directory. Explicit paths override these defaults.

### How the correction works

1. The pupil is an opening in the iris. The cornea bends light from the pupil rim. A camera sees an [apparent opening that changes with viewing angle](https://pmc.ncbi.nlm.nih.gov/articles/PMC6597540/). Light from the reflected scene takes a [separate path off the outer surface](https://pmc.ncbi.nlm.nih.gov/articles/PMC8516786/).
2. The tracker follows the **outer iris**. For each eye it subtracts the midpoint of the two eye corners from the iris center and divides both components by the iris radius. It also measures the distance between corners in those same units. This reduces sensitivity to the size of the face in the frame.
3. Roll defines the local horizontal and vertical directions. A regression combines the measurements with head yaw, pitch and eye side to predict a direction relative to the camera. It learns a correction from recorded target positions. Individual corneal refraction and the offset between optical and visual axes remain uncertain.
4. The code finds the point on the spherical cornea where light from this direction would reflect into the camera. It projects that point into the displayed panel, including any mirrored input, field of view or view offset. It estimates both eyes separately. They can disagree.

### Reading the report

`gaze.frames` has one record per source frame. `frame` is the zero-based input index, including a `--range` start. A and B refer to image left and right in the upright recording. Read `panel_order` for display order. With `status: ok`, `ray` is a 3D unit direction, `iris` and `pixel` are the tracked center and specular point in upright source pixels, and `panel` is the ring position in that eye's output panel. `gaze.shown` counts visible estimates for each eye.

| Value of `anchor` | How the corneal center was estimated |
| --- | --- |
| `preview` | A nearby match to the reflected portrait preview in a window with a validation score provides a lens proxy. |
| `tentative preview` | The phone match has local support but at least one contributing window lacks a validation score. |
| `inferred` | No usable phone reference. The model uses the predicted direction and an assumed 5° nasal offset. This can keep the mark close to the iris center even as the direction changes. |

An anchor describes geometry, independently of whether a sharpening filter was accepted. Changing anchors can move the marker abruptly. Avoid interpreting a jump as an eye movement without checking the report. Blinks, unstable pose, disagreement about the iris location and out-of-view projections can suppress a marker. Check `status` for the reason. Availability measures coverage. It cannot establish the true fixation point.

### Using a separate calibration

The JSON calibration contains a finite 11 × 2 matrix under `w`. The local benchmark format with `w` inside fold `5` is also accepted.

The example below fits a linear model from labeled measurements. Each tuple in `observations` represents one eye. Use both eye sides, varied head orientations and known gaze targets. Reserve separate recordings to check accuracy.

* `shift` is the 2D vector from the eye-corner midpoint to the iris center, divided by iris radius. `width` is corner separation divided by that radius.
* `head` contains yaw and pitch. `roll` is the clockwise head tilt. All angles are in degrees. In upright, unmirrored frames, `side` is −1 on image left and +1 on image right.
* `direction` is the known unit direction from this eye to the target in the lens-relative basis from [corrected_ray](../eyepov/autogaze.py). Its positive z axis points toward the lens. Use the known target to compute this vector independently of the model.

```python
import json
from pathlib import Path

import numpy as np
from eyepov.pose import pose_features

def fit_gaze(observations, output):
    rows, targets = [], []
    for shift, head, roll, side, width, direction in observations:
        x, mat = pose_features(shift, head, roll, side, width)
        rows.append(x)
        targets.append(mat @ np.asarray(direction)[:2])
    if len(rows) < 11:
        raise ValueError("Collect more labeled eye observations")
    w, _, rank, _ = np.linalg.lstsq(rows, targets, rcond=None)
    if rank < 11:
        raise ValueError("Vary the gaze targets, eye sides and head poses")
    Path(output).write_text(json.dumps({"w": w.tolist()}, allow_nan=False), encoding="utf-8")
```

Call `fit_gaze(observations, "fit.json")` and pass the saved file to `--gaze-calibration`. Full rank alone does not guarantee reliable estimates. To exercise the pipeline without real calibration data or face images, run `python -m unittest discover -s tests -p test_autogaze.py`. Those tests supply simulated landmarks and weights.

## Try the geometry

These experimental Python helpers take measurements you supply.

Use upright, unmirrored pixels. Image x increases to the right, y increases downward and positive z points toward the camera. Head angles are in degrees, positive for yaw to image right, pitch down and clockwise roll. Use `side=-1` for the eye on image left and `side=1` for image right.

This synthetic example keeps the ellipse and eye corners fixed while changing the assumed head angle.

```python
from eyepov.pose import ellipse_axes, resolve

# Center x and y, two diameters in pixels, first axis angle in degrees.
ellipse = (240, 150, 80, 100, 0)
axes = ellipse_axes(ellipse)
for yaw in (0, 30):
    result = resolve(
        axes, center=ellipse[:2], radius=50,
        corners=[(150, 171.5), (350, 171.5)],
        head=(yaw, 0), roll=0, side=-1,
    )
    pick = result["pick"]
    print(yaw, "undecided" if pick is None else "AB"[pick])
```

The frontal case prints `0 undecided`. A 30° turn gives `30 A`. Check `pick` before drawing a marker. Its values are 0 for A, 1 for B and `None` for insufficient evidence. The `reason` field explains an abstention. A weak preference can still appear in `choice`.

* [`eyepov.pose`](../eyepov/pose.py) computes the two axes and compares them with head pose and eye-corner measurements. Use half the larger iris diameter as the radius. Pass `None` for missing cues. A cropped or poorly fitted iris can make both candidates unreliable.
* [`eyepov.gaze`](../eyepov/gaze.py) offers another approach when the camera lens is visible in the reflection. `estimate` uses its location, the iris and camera intrinsics to estimate a ray. `reflection_pixel` and `panel_pixel` locate that ray in the original eye and rectified reflection. `closest` checks how closely two rays approach each other in 3D. A small gap alone cannot establish fixation.

## Checks on phone recordings

Eight iPhone recordings contained 2,701 frames. Both eyes had estimates in 2,133 frames (79.0%), one eye had an estimate in 330 frames, and 238 frames had neither. Coverage for both eyes ranged from 26.1% to 100% across clips. The weakest recording had gaps in tracking and disagreement between the face landmarks and iris tracker.

Across the 4,596 displayed eye estimates, 1,437 had a preview reference with a validation score, 2,136 used tentative preview matches and 1,023 inferred the corneal center. These phone recordings have no measured fixation targets. The comparison below uses a separate labeled dataset.

## What the labeled test measured

A separate experiment used all 5,880 photographs from the [Columbia Gaze Data Set](https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/). Four people supplied the development and training data. The other 52 supplied 10,920 eye observations, of which 8,661 had usable measurements. The reference was each person's instructed target.

At **±30° head turn**, 3,078 of 4,368 eye observations were usable. The table shows how often each method picked the closer of the two iris directions. It excludes 145 ties.

| Method | Closer direction chosen |
| --- | ---: |
| Head direction alone | 53.9% |
| Geometric preference using head and eye corners | 67.7% |
| Trained model without explicit yaw or pitch | 66.5% |
| Trained model with yaw and pitch | 73.7% |

The more conservative geometric `pick` selected a direction on only 651 of 4,368 observations. Of its 637 non-tied decisions, 576 were correct (90.4%). This higher rate applies only to the subset where it made a decision.

On all 3,078 usable observations, the trained model averaged **21.15°** of angular error when restricted to A or B. Re-estimating the tilt as well reduced that to **10.16°**. Always predicting the camera gave 11.97°. Columbia targets span only ±15° horizontally and ±10° vertically. Performance on close phone recordings or stronger side profiles remains uncertain.

The comparison video uses this separate regression for the second estimate. The projection still uses the phone as a reference for the corneal mirror. The repository provides `pose_features` and `calibrated_axis` for use with your own weights. It does not distribute the training data or fitted weights.

**Dataset credit.** Brian A. Smith, Qi Yin, Steven K. Feiner and Shree K. Nayar, [Gaze Locking: Passive Eye Contact Detection for Human–Object Interaction](https://cave.cs.columbia.edu/old/publications/pdfs/Smith_UIST13.pdf), UIST 2013. Columbia makes the dataset available for non-commercial use.
