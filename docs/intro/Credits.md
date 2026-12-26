# Eyeballing · From the iris to the reflected scene

[Full-screen iPhone](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/Eyeballing-iPhone.mp4) · [Vertical 9:16](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/Eyeballing-Vertical.mp4) · [Transcript](Transcript.md) · [English captions](Eyeballing.srt) · [Gaze excerpt](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/How-gaze-works.mp4)

The two 3:03 editions share narration and chapter timing. The full-screen cut displays English captions. The 9:16 edition has selectable English subtitles. The [36-second excerpt](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/How-gaze-works.mp4) covers 01:51.5–02:27.5. Keep these credits with the videos.

## Photographs and recordings

The indicated image licenses also cover the corresponding adaptations. The production uses crops, resizing, exposure and color correction, mirror reversal, rectilinear projection, overlays and animated transitions. The silent README preview uses the studio eye, the eye cutaway and the contributor recording.

* **00:00 and 00:12.5** — [Self portrait in eye](https://commons.wikimedia.org/wiki/File:Self_portrait_in_eye.jpg) by Unununium272 with earlier edge cleanup by Jaybear. [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The inner ellipse follows the transition from the pupil to the iris. The dashed section crosses a bright studio umbrella that obscures the boundary.
* **00:07.5** — The title uses a darkened crop from [High-Resolution Iris Picture](https://commons.wikimedia.org/wiki/File:High-Resolution_Iris_Picture.jpg) by jakemaheu. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
* **00:31 and 01:45.5** — [Through your eyes](https://commons.wikimedia.org/wiki/File:Castle_using_eye_for_wide_angle_lens.jpg) by D L (Diego Lapetina). [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The first animation shows the mirror reversal and projection. The second compares mirror orientations using the same eight building edges.
* **00:41–01:14.5, 01:20.42–01:45.5, 02:05–02:27.5 and 02:41–02:53** — Contributor iPhone recordings. Full frames accompany synchronized eye crops or filtered views. The tracking plot includes motion of the head and camera. The standalone comparison and README still come from the same contributor.
* **01:14.5** — [Close-up video of a human brown eye flickering](https://www.pexels.com/video/close-up-video-of-a-human-brown-eye-flickering-32198166/) by Emirhan Emiroğlu. [Pexels license](https://www.pexels.com/license/). The projection compares the reflection before and after subtracting a temporal estimate of the iris pattern.
* **01:34.5** — The [reference package photograph](https://oag.ca.gov/system/files/tobacco-directory-photos/Camel%2099%20Filter_1.jpg) comes from the California Department of Justice tobacco directory. It was reduced to grayscale, resampled and blurred separately for comparison. It contributed no pixels to the reconstruction.
* **02:27.5** — [People of Yeniköy, Saimbeyli 04](https://commons.wikimedia.org/wiki/File:People_of_Yenik%C3%B6y,_Saimbeyli_04.jpg) by Zeynel Cebeci. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
* **02:34** — [Elderly Gambian woman face portrait](https://commons.wikimedia.org/wiki/File:Elderly_Gambian_woman_face_portrait.jpg) by Ferdinand Reus. [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The figure and post are interpretations of reflected shapes.
* **02:53** — [Child looking at camera](https://commons.wikimedia.org/wiki/File:Child_looking_at_camera_%28Unsplash%29.jpg) by Jeffrey Eisen. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). A figure in red appears in both reflected views.

## Production and measurements

The original instrumental recording, ray diagram, sampling grid and tracking graphics were made for this introduction. English narration was synthesized locally using Kokoro v1.0 with the `af_heart` voice and kokoro-onnx.

The full-frame recording at 01:20 supplies an approximate lens location from the reflected preview. The two directions shown from above can miss vertically. The first estimate uses a spherical eye model and an assumed optical-to-visual axis offset. The second uses head orientation, eye corners and iris position. The same corneal geometry places both markers on the reflection. The exact fixation is unknown. [Gaze methods and checks](../gaze.md).

The curved grid follows the package edges across 96 eye crops at 88 distinct times. Using the [phone width of 77.8 mm](https://support.apple.com/en-ie/111830) for scale assumes comparable distance and tilt. The illustrated frame gives about 57 × 96 mm. The median dimensions over three frames are 57 × 98 mm. Other packages can have similar proportions and shading. The image cannot confirm lettering, contents or brand.

The side view gives two possible directions from a single fitted iris. Seven of the eight traced building edges fit the second orientation better. That test compares the geometry of the reflected scene. It cannot establish the subject's actual point of attention. See [Nishino and Nayar on corneal imaging](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf#page=6).

Head orientation and corner positions were measured with MediaPipe Face Landmarker. The separate research model uses the [Columbia Gaze Data Set](https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/). Brian A. Smith, Qi Yin, Steven K. Feiner and Shree K. Nayar, [Gaze Locking: Passive Eye Contact Detection for Human–Object Interaction](https://cave.cs.columbia.edu/old/publications/pdfs/Smith_UIST13.pdf), UIST 2013, pp. 271–280. The dataset is for non-commercial use. No Columbia images or fitted weights are included in this release.


## New diagrams and iPhone footage

The eye cutaway at 01:51.5 uses a simplified spherical surface and a single effective refractive index. The rays follow Snell’s law and the reflection law. The apparent edge is the intersection of backward extensions of neighboring refracted rays. The drawing illustrates the camera's view. It does not measure this person's anatomy. See [A model of the entrance pupil of the human eye](https://pmc.ncbi.nlm.nih.gov/articles/PMC6597540/) and [The pupil-size artefact across time, viewing direction, and different eye trackers](https://pmc.ncbi.nlm.nih.gov/articles/PMC8516786/).

The offset shown at 02:05 is the magnitude of the measured displacement divided by the iris radius. The model uses the two components separately, together with normalized eye width, eye side and head orientation. It estimates a population relationship using known targets. There is no per-person optical calibration.

At 02:16.5 the graphs use the automatic output from the phone and package example. Each angle is relative to the ray back toward the lens from that eye. The two grids have separate origins. Their dots do not measure a common point of fixation. The rings on the reflections are illustrative markers. Their position may shift if the phone preview can no longer be located reliably.

The recordings at 02:41 and 02:46 show synchronized full-frame and automatic reflection views at quarter speed. The enlarged lower view of the hand comes from the earlier unmarked reconstruction of the same exposures. Its shape permits several interpretations. A second cigarette pack is a possibility only.
