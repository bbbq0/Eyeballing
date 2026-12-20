# Eyeballing

Eyeballing turns a close-up video into synchronized, full-color views of the reflections in both eyes. It runs locally on a CPU using OpenCV, NumPy and PyAV. The output estimates the scene reflected by the cornea. It cannot tell where someone was looking or verify fine print.

![A synthetic chart reconstructed from two moving spherical mirrors. Both views recover an orange circle to the left of a green rectangle.](docs/synthetic.png)

*The example uses a synthetic color chart. The small panels show the recorded mirror images. The large panels show the rectilinear reconstruction at quarter speed.*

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

Open `results/auto/synthetic_eyepov.mp4`. The demo generates a 24-frame input with known eye centers. It exercises motion compensation, projection, color rendering and video encoding. The separate [tests](tests) check phone calibration, tracking gaps and geometry.

## Process a recording

On Windows, drop a video onto [Reflect.cmd](Reflect.cmd) after setup. Alternatively, activate the environment and use the installed command from any directory.

```sh
eyepov closeup.mov --range 0:120 --projection rectilinear
```

1. Start with a short clip in which both eyes are large, sharp and unobstructed. A 4K frame can still contain very small irises.
2. Open the `_detect.jpg` file. The green circles should follow both iris rims. If they miss, start at a clearer frame or supply `--eyes X1,Y1,X2,Y2` in upright video pixels.
3. Review the silent MP4 and the JSON report in `results/auto/`. Check the valid frame counts and the `screen` section before interpreting a result. Remove `--range` to process the whole video.

Use the default fisheye projection for a wider view, or `--projection rectilinear` to straighten lines near the center. For real-time playback, add `--speed 1`. See the [processing guide](docs/guide.md) for the camera model, filter settings and other options.

## What the phone screen contributes

A reflected camera preview can act as a calibration target. Eyeballing searches for a small, delayed copy of the video, tests both horizontal orientations and checks candidate filters on later frames. It estimates sharpening and color gain separately. Weak matches retain the default filter. The reconstructed scene uses only pixels from the eye crops.

In a [six-clip test on public footage](docs/validation.md), automatic detection produced four two-eye renders. None of the four supported phone calibration. The brightest feature in an eye can easily be a window or light.

## Privacy and limitations

Only process footage you have permission to analyze. The detection image includes the original frame, the video shows eye crops and the report contains filenames. Review outputs before sharing. The application does not upload footage.

Small reflections, saturated highlights, glasses, motion blur and compression limit what survives. Fusion can reduce noise, but sharpening can also amplify artifacts. The project includes no personal recordings or object-identification dataset.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python -m eyepov --help
```

The synthetic tests run offline once dependencies are installed. The [validation notes](docs/validation.md) explain how to repeat the separate stock-video checks.
