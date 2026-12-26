# Eyeballing

Eyeballing reconstructs synchronized, full-color reflections from both eyes in a video. A high-resolution selfie can work when the irises are sharp and large enough in the frame. The reconstruction runs locally on a CPU using OpenCV, NumPy and PyAV.

## Narrated introduction · 3:03

[![The iris rim, light refracting through the cornea, an iris center measured between two eye corners, and estimated gaze in both reflections.](docs/media/intro.webp)](https://github.com/bbbq0/Eyeballing/releases/tag/intro-v4)

[**Vertical MP4 · 9:16**](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/Eyeballing-Vertical.mp4) · [**Full-screen iPhone MP4**](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/Eyeballing-iPhone.mp4) · [**How gaze works · 36 seconds**](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/How-gaze-works.mp4)

The vertical edition has selectable English subtitles. The iPhone edition keeps captions visible. [Transcript](docs/intro/Transcript.md) · [English captions](docs/intro/Eyeballing.srt) · [Credits](docs/intro/Credits.md)

| Time | What to watch |
| --- | --- |
| 00:41 | The iris tracks keep the reflections steady as the head moves. |
| 01:25 | A curved grid aligns 96 views of a small package. |
| 01:51 | A cutaway shows why the pupil appears shifted and how the scene reflects off the cornea. |
| 02:05 | The model combines iris position, eye corners and head orientation to estimate a direction for each eye. |
| 02:27 | Wider portraits and two phone recordings show how much detail survives. |

## Optional gaze estimation

[![A comparison of the reflected-lens and head-pose estimates. The phone outline is mint, the package is amber and the estimated direction is white.](docs/media/gaze.jpg)](https://github.com/bbbq0/Eyeballing/releases/download/intro-v3/Gaze-comparison.mp4)

[Watch the half-speed comparison](https://github.com/bbbq0/Eyeballing/releases/download/intro-v3/Gaze-comparison.mp4) · [Set up gaze and read the results](docs/gaze.md#add-gaze-to-a-video)

Add `--gaze` to draw a mint ring in each reconstructed view and save per-frame directions in JSON. This experimental option is off by default. It needs MediaPipe, a local Face Landmarker model and [your own calibration coefficients](docs/gaze.md#using-a-separate-calibration). The model files and research weights are separate from this repository.

```sh
python -m eyepov selfie.mov --gaze --gaze-model face_landmarker.task --gaze-calibration fit.json -o results/gaze.mp4
```

On Windows, you can also drop a recording onto [ReflectGaze.cmd](ReflectGaze.cmd) after [setup](docs/gaze.md#add-gaze-to-a-video). Use [Reflect.cmd](Reflect.cmd) for the original unmarked view.

**What the rings mean.** Both markers appeared in 2,133 of 2,701 frames across eight phone recordings. The pipeline withholds estimates when tracking or geometry checks fail. A marker can jump if the reflected phone disappears. In the comparison above, both methods favor the phone, but the recordings have no measured fixation target. [Coverage and accuracy tests](docs/gaze.md#what-the-labeled-test-measured)

## Keeping a reflection at the edge

In **sample 13**, the first circle follows the dark pupil. That cuts through the white studio reflector. Fitting the outer iris brings the entire bright patch into view.

![The source eye with orange and mint circles, then two 170-degree views. The white reflector is clipped on the left in the first projection and visible in full in the second.](docs/media/sample-13.jpg)

Both projections use the same photograph, field of view and brightness adjustment. Starting from a 345 px radius, the still-image detector estimated 628 px from one visible arc. The share of the white patch inside the frame rose from **63% to 100%**. The video option requires evidence on both sides of the iris.

[Reproduce sample 13](docs/outer-iris.md#sample-13) · [More examples](docs/outer-iris.md#other-reflections) · [Results on 64 examples](docs/outer-iris.md#what-the-tests-showed)

*Adapted from [Self portrait in eye](https://commons.wikimedia.org/wiki/File:Self_portrait_in_eye.jpg) by Unununium272. Annotated and reprojected under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).*

## Reading a reflection in a still photograph

In **sample 12A**, a camera lens overlaps the pupil. The color filter reduces the brown iris, but also darkens the writing on the lower rim. Straightening that rim and increasing local contrast makes the numbers easier to read.

![Three views of the reflected lens and four strips of the same inscription. The last strip shows the lower rim with local contrast enhanced.](docs/media/iris-lens.jpg)

[Reproduce the lens comparison](docs/iris-color.md#sample-12a) · [Studio reflector](docs/iris-color.md#sample-13a) · [23-frame video check](docs/iris-color.md#when-multiple-frames-are-available)

*Adapted from [High-Resolution Iris Picture](https://commons.wikimedia.org/wiki/File:High-Resolution_Iris_Picture.jpg) by jakemaheu. Cropped, reprojected, filtered, straightened and labeled under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

## Video preview

![Three eye crops with the original projection and the reflection after single-eye iris subtraction. Bright rectangular features survive while some radial texture remains.](docs/media/iris.webp)

*Three public macro videos, played at eight frames per second. Watch the bright rectangles in the brown eye and the remaining iris fibers in the blue eye. [Footage credits](docs/validation.md#animation-credits)*

[Quick start](#quick-start) · [Two-eye matching](#optional-iris-separation) · [More recordings](#more-recordings) · [Processing guide](docs/guide.md)

## Quick start

Use Python 3.12 or 3.13 in a fresh environment. From a checkout on Windows, run the following in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m examples.synthetic
```

On macOS or Linux, use the following commands.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m examples.synthetic
```

Open `results/auto/synthetic_eyepov.mp4` and compare it with the [expected synthetic result](docs/synthetic.png). The demo generates a 24-frame input with known eye centers. It exercises motion compensation, projection, color rendering and video encoding. The separate [tests](tests) check phone calibration, tracking gaps and geometry.

## Process a recording

On Windows, drop a video onto [Reflect.cmd](Reflect.cmd) after setup. Alternatively, activate the environment and use the installed command from any directory.

```sh
eyepov closeup.mov --range 0:120 --projection rectilinear
```

1. Start with a short clip in which both eyes are large, sharp and unobstructed. A 4K frame can still contain very small irises.
2. Open the `_detect.jpg` file. The green circles should follow both iris rims. If they miss, start at a clearer frame or supply `--eyes X1,Y1,X2,Y2` in upright video pixels.
3. Review the silent MP4 and the JSON report in `results/auto/`. Check the valid frame counts and the `screen` section before interpreting a result. Remove `--range` to process the whole video.

Use the default fisheye projection for a wider view, or `--projection rectilinear` to straighten lines near the center. For real-time playback, add `--speed 1`. See the [processing guide](docs/guide.md) for the camera model, filter settings and other options.

If a reflection disappears at the edge, `--full-iris` fits the tracked iris in a circular view. If the detection circle follows the pupil, add `--outer-iris` to [check the boundary before tracking](docs/guide.md#optional-outer-iris-check). Both options are off by default.

```sh
eyepov closeup.mov --outer-iris --full-iris -o results/overview.mp4
```

## Optional iris separation

A stationary reflection can disappear into a background estimate because it stays in the same place as the iris. With two clear eyes, `--stereo-iris` looks for the same shapes from slightly different angles. It accounts for parallax by aligning small regions individually. Both switches below are experimental and off by default.

```sh
eyepov closeup.mov --projection rectilinear --stereo-iris -o results/stereo.mp4
eyepov closeup.mov --projection rectilinear --separate-iris -o results/independent.mp4
```

| Option | What it does |
|---|---|
| [`--separate-iris`](docs/separation.md) | Estimates shading and iris texture independently for each eye before projection. |
| [`--stereo-iris`](docs/stereo.md) | Includes that step and uses matching areas from the other eye to adjust each view. Uncertain regions keep the independent estimate. |

Both options use the burst engine. Review `stereo_iris.frames` in the JSON report for matching coverage, tracking gaps and fallback frames.

![Each row pairs an original eye crop on the left with the reconstructed view from that eye on the right. The two views show a phone and a small rectangle.](docs/media/reflections.webp)

*Each row pairs an unfiltered camera crop with the reconstructed POV from the same frame at quarter speed. The reconstruction reverses the mirror image, so the small package appears to the left of the phone. Both eyes show a dark band across it. The writing is too small to read.*

![The top row shows both original eyes. Below it the right reflection is aligned to the left, then averaged only in supported regions.](docs/media/alignment.webp)

*The top row shows the original eye crops. The bottom row shows how the reflections line up before final projection. Black masks hide unsupported regions. The last panel shows a diagnostic average. The exported movie keeps both views.*

In this 365-frame recording, 250 frames supported some two-eye correction. Those matches covered 18% of the central eye area on average. The sharper eye alone preserved slightly more contrast in the band. [Test results and limitations](docs/validation.md#two-eye-results)

## More recordings

![Two more recordings with synchronized original eye crops and reconstructed views. Labels distinguish two-eye matches from single-eye fallback.](docs/media/indoor.webp)

*Two more indoor recordings, with the left eye above the right. The status below the views changes when the matcher loses support.*

![Three public portrait tests with a tracked eye crop and two projected views, including a blink and a tracking gap.](docs/media/portraits.webp)

*Public footage at quarter speed. The outdoor close-up retains a bright horizontal feature. The portrait and studio clips show how a blink can interrupt tracking. [Footage credits](docs/validation.md#animation-credits)*

## What the phone screen contributes

A reflected camera preview can act as a calibration target. Eyeballing searches for a small, delayed copy of the video, tests both horizontal orientations and checks candidate filters on later frames. It estimates sharpening and color gain separately. Weak matches retain the default filter. The reconstructed scene uses only pixels from the eye crops.

In a [six-clip test on public footage](docs/validation.md), automatic detection produced four two-eye renders. None of the four supported phone calibration. The brightest feature in an eye can easily be a window or light.

## Privacy and limitations

Only process footage you have permission to analyze. The detection image includes the original frame, the video shows eye crops and the report contains filenames. Review outputs before sharing. The application does not upload footage.

Small reflections, saturated highlights, glasses, motion blur and compression limit what survives. Fusion can reduce noise, but sharpening can also amplify artifacts. The animations use selected, processed excerpts from three contributor recordings and six public clips. The animations include original eye crops. The narrated introduction and its preview also show full selfie frames shared with permission. Full source recordings, their original audio, face detection frames and local reports stay out of the repository.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python -m eyepov --help
```

The synthetic tests run offline once dependencies are installed. The [validation notes](docs/validation.md) explain how to repeat the separate stock-video checks.
