# Estimating gaze in a corneal reflection

[Quick start](../README.md) · [Watch the half-speed comparison](https://github.com/bbbq0/Eyeballing/releases/download/intro-v3/Gaze-comparison.mp4)

An iris viewed at an angle looks like an ellipse. Two different eye directions can produce the same outline. Head orientation and the position of the iris between the eye corners can help choose between them. A person can also turn their eyes independently of their head.

![The original portrait and both eye reflections, with the lens estimate and the head-and-corner estimate on identical frames.](media/gaze.jpg)

White marks the estimated direction, mint outlines the phone preview and amber traces the pack. Each angle measures the distance from the estimate to an object's center. A smaller angle means a closer match.

In this recording, both estimates and both object outlines were available for **64 eye observations across 57 of 365 frames** using direct pack fits. The new estimate fell inside the preview 61 times and inside the pack outline zero times. Even pointing straight at the camera favored the phone center in all 64 observations. The actual fixation was unknown. The clip illustrates how to compare estimates but cannot establish which method is more accurate.

## Try the geometry

These experimental Python helpers take measurements you supply. The command line still reconstructs reflections without automatically estimating gaze.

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
