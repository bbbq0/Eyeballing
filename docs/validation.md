# Validation

[Quick start](../README.md) · [Processing guide](guide.md)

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

The results show why eye size, focus and timing matter. There are no ground-truth gaze, preview or scene labels. These counts measure tracking coverage only. A bright reflection or an accepted frame does not verify a particular object or marking. No third-party media is distributed here.
