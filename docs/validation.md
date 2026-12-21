# Validation

[Quick start](../README.md) · [Processing guide](guide.md)

See the [outer iris comparison](outer-iris.md#what-the-tests-showed) for boundary checks on 95 eyes, the separate rules used at video startup and the [sample 13 reproduction](outer-iris.md#sample-13).

## Tests without external footage

Run `python -m unittest discover -s tests -v` from a checkout after installation. The suite checks the two projection models, eye tracking gaps, preview orientation and delay, chroma correction, invalid automatic eye pairs, kernel loading and an end-to-end H.264 round trip. The codec test checks that an asymmetric color chart appears in the correct orientation in both panels.

## Six public clips

Three selfie videos and three front-facing portraits from Pexels were tested on Windows using Python 3.13.14, NumPy 2.5.5, OpenCV contrib headless 5.1.0.95 and PyAV 19.1.0. The sources are linked below. Download an original from its source page and run the same command on its local path. The tests use frames 0 through 71 with the default burst engine, automatic detection, automatic calibration and no manual eye positions.

```sh
eyepov clip.mp4 --range 0:72 --projection rectilinear
```

| Source and creator | Decoded pixels | Iris radius A / B (px) | Usable frames A / B | Outcome |
|---|---:|---:|---:|---|
| [Indoor selfie](https://www.pexels.com/video/a-young-man-taking-a-selfie-video-inside-his-home-5528003/) · Tony Schnagl | 3840 × 2160 | — | — | Inconsistent pair rejected |
| [Lake selfie](https://www.pexels.com/video/a-man-taking-a-selfie-video-in-diving-into-the-lake-5382542/) · 8 K Lover of aerials and photography. | 3840 × 2160 | 24.4 / 23.7 | 47 / 45 | Rendered, small irises |
| [Vertical selfie](https://www.pexels.com/video/man-recording-a-selfie-video-8135646/) · ANTONI SHKRABA production | 1080 × 1920 | 18.1 / 18.5 | 29 / 38 | Rendered, small irises |
| [Studio portrait](https://www.pexels.com/video/young-woman-smiling-looking-at-camera-5337114/) · Andy Barbour | 3840 × 2160 | 44.2 / 38.6 | 66 / 41 | Rendered |
| [Outdoor close-up](https://www.pexels.com/video/close-up-video-of-a-woman-smiling-8055351/) · Hanna Pad | 2560 × 1440 | — | — | Eyes closed at the start, no pair acquired |
| [Vertical portrait](https://www.pexels.com/video/a-woman-looking-at-the-camera-and-smiling-8724212/) · Tima Miroshnichenko | 2160 × 4096 | 53.5 / 52.2 | 66 / 65 | Rendered |

A and B are the image-left and image-right eyes in the upright recording. Counts are the tracker's accepted frames per eye out of 72. A dash means acquisition failed before tracking. Each successful render contains both views and marks rejected frames. All four retained the default filter. No phone preview passed validation.

The indoor selfie exposed a false positive during development. The original detector selected furniture. The revised automatic detector checks relative radii, separation and vertical alignment before tracking. It rejected that pair and preserved the four two-eye results. This example helped tune the check and cannot establish its accuracy on new scenes.

## Follow-up runs

* **Outdoor close-up.** Repeating the test with `--range 108:180` after the eyes opened produced 72 and 62 usable frames, with radii of 88.6 and 85.0 pixels. Both screen matches were ambiguous.
* **Vertical selfie.** Processing all 288 frames without `--range` yielded 188 and 240 usable frames. Neither eye accepted calibration in any of its five windows.

The results show why eye size, focus and timing matter. There are no ground-truth gaze, preview or scene labels. These counts measure tracking coverage only. A bright reflection or an accepted frame does not verify a particular object or marking.

## Two-eye results

The [optional matching step](stereo.md) runs after each eye has been processed separately. Both eyes must be tracked and have a native reference radius of at least 25 pixels. These results use the same inputs as the table above with `--stereo-iris`. The outdoor run uses the open-eye segment. The single-eye stage includes an extra closure check that can reduce the usable frame count.

| Clip | Total frames | Both tracked | Frames with a match | Mean matched area on those frames |
|---|---:|---:|---:|---:|
| Outdoor close-up | 72 | 62 | 62 | 21.1% |
| Vertical portrait | 72 | 65 | 64 | 21.8% |
| Studio portrait | 72 | 19 | 9 | 12.5% |
| Lake selfie | 72 | 43 | 0 | Small irises |
| Vertical selfie | 72 | 12 | 0 | Small irises |
| Indoor phone and package | 365 | 348 | 250 | 18.1% |

The last row is the contributor recording in the [two-eye demonstration](../README.md#optional-iris-separation). It used a 130° rectilinear projection and center offsets of `0,-0.21` and `0,-0.13` for the left and right views. A separate check used 64 later phone-preview samples at 48 times with the earlier pose, orientation and delay fixed. Mean luminance correlation with the preview rose from 0.737 with independent processing to 0.746 with two-eye correction. One eye improved while the other declined slightly. These samples are correlated in time. They measure agreement with the preview, which cannot establish what was printed on the package.

The package spanned about 11 to 16 source pixels in width. A broad dark band was visible independently in both eyes across six selected nearby frame pairs before blending. The band was chosen after inspecting the crops. The stereo adjustment slightly reduced its contrast. Compare the independent views before interpreting a shared feature, since the two corrected views contain information from each other.

## Animation credits

The [README](../README.md) uses short, silent WebP loops. The public examples combine tracked crops, reconstructed views and processing diagnostics from videos made available under the [Pexels license](https://www.pexels.com/license/). The creators provided the source footage. The reconstructions and analysis are by this project.

| Loop | Footage in playback order |
|---|---|
| [Iris subtraction](media/iris.webp) | [Brown eye](https://www.pexels.com/video/close-up-video-of-a-human-brown-eye-flickering-32198166/) by Emirhan Emiroğlu, [blue eye](https://www.pexels.com/video/a-woman-with-blue-eyes-13770948/) by Mizuno K, [blue-gray eye](https://www.pexels.com/video/close-up-video-of-blue-eye-opening-and-closing-36079579/) by Florian Delée |
| [Portrait tests](media/portraits.webp) | [Outdoor close-up](https://www.pexels.com/video/close-up-video-of-a-woman-smiling-8055351/) by Hanna Pad, [vertical portrait](https://www.pexels.com/video/a-woman-looking-at-the-camera-and-smiling-8724212/) by Tima Miroshnichenko, [studio portrait](https://www.pexels.com/video/young-woman-smiling-looking-at-camera-5337114/) by Andy Barbour |
| [Synchronized reflections](media/reflections.webp) and [alignment](media/alignment.webp) | Same contributor recording, frames 240 through 268. The first pairs original eye crops with the center of each projected view. The second shows those eyes above the independent estimates, alignment and a masked linear-light average. |
| [Other indoor tests](media/indoor.webp) | Two additional contributor recordings with synchronized original eye crops, a 115° projection and the optional matcher enabled. |

For all three contributor recordings, each eye crop comes from the same numbered frame of the camera recording as the reconstruction. The crops follow the iris and retain camera orientation. They are resized for display without color correction, sharpening or background subtraction. The reconstructed panels use neighboring frames and reverse the corneal mirror image.

For the single-eye macro tests the initial eye positions were supplied manually. Both projected views have the same display gain within each clip. The portrait tests used automatic detection. During tracking gaps the eye thumbnail can come from a nearby usable exposure. The animations use lossy compression, so use original pixel arrays for measurements.
