# Eyeballing · From the iris to the reflected scene

[Full-screen iPhone](https://github.com/bbbq0/Eyeballing/releases/download/intro-v3/Eyeballing-iPhone.mp4) · [Vertical 9:16](https://github.com/bbbq0/Eyeballing/releases/download/intro-v3/Eyeballing-Vertical.mp4) · [Transcript](Transcript.md) · [English captions](Eyeballing.srt) · [Gaze comparison](https://github.com/bbbq0/Eyeballing/releases/download/intro-v3/Gaze-comparison.mp4)

The two 2:25 editions have identical narration and timing. The iPhone edition displays English captions. The 9:16 edition has selectable subtitles. The [31-second excerpt](https://github.com/bbbq0/Eyeballing/releases/download/intro-v3/Gaze-and-reflection.mp4) covers 01:20.5–01:51.5. The separate comparison plays the full contributor recording at half speed, without camera audio. Keep these credits with the videos.

## Photographs and recordings

The indicated image licenses also cover the corresponding adaptations. The production uses crops, resizing, exposure and color correction, mirror reversal, rectilinear projection, overlays and animated transitions. The silent README preview uses the studio eye, optics illustration, contributor recording and final wider portrait.

* **00:00 and 00:12.5** — [Self portrait in eye](https://commons.wikimedia.org/wiki/File:Self_portrait_in_eye.jpg) by Unununium272 with earlier edge cleanup by Jaybear. [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The inner ellipse follows the transition from the pupil to the iris. The dashed section crosses a bright studio umbrella that obscures the boundary.
* **00:07.5** — The title uses a darkened crop from [High-Resolution Iris Picture](https://commons.wikimedia.org/wiki/File:High-Resolution_Iris_Picture.jpg) by jakemaheu. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
* **00:31 and 01:45.5** — [Through your eyes](https://commons.wikimedia.org/wiki/File:Castle_using_eye_for_wide_angle_lens.jpg) by D L (Diego Lapetina). [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The first animation shows the mirror reversal and projection. The second compares mirror orientations using the same eight building edges.
* **00:41–01:14.5, 01:20.42–01:45.5 and 02:05–02:15** — Contributor iPhone recordings. Full frames accompany synchronized eye crops or filtered views. The tracking plot includes motion of the head and camera. The standalone comparison and README still come from the same contributor.
* **01:14.5** — [Close-up video of a human brown eye flickering](https://www.pexels.com/video/close-up-video-of-a-human-brown-eye-flickering-32198166/) by Emirhan Emiroğlu. [Pexels license](https://www.pexels.com/license/). The projection compares the reflection before and after subtracting a temporal estimate of the iris pattern.
* **01:34.5** — The [reference package photograph](https://oag.ca.gov/system/files/tobacco-directory-photos/Camel%2099%20Filter_1.jpg) comes from the California Department of Justice tobacco directory. It was reduced to grayscale, resampled and blurred separately for comparison. It contributed no pixels to the reconstruction.
* **01:51.5** — [People of Yeniköy, Saimbeyli 04](https://commons.wikimedia.org/wiki/File:People_of_Yenik%C3%B6y,_Saimbeyli_04.jpg) by Zeynel Cebeci. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
* **01:58** — [Elderly Gambian woman face portrait](https://commons.wikimedia.org/wiki/File:Elderly_Gambian_woman_face_portrait.jpg) by Ferdinand Reus. [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The figure and post are interpretations of reflected shapes.
* **02:15** — [Child looking at camera](https://commons.wikimedia.org/wiki/File:Child_looking_at_camera_%28Unsplash%29.jpg) by Jeffrey Eisen. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). A figure in red appears in both reflected views.

## Production and measurements

The original instrumental recording, ray diagram, sampling grid and tracking graphics were made for this introduction. English narration was synthesized locally using Kokoro v1.0 with the `af_heart` voice and kokoro-onnx.

The full-frame recording at 01:20 supplies an approximate lens location from the reflected preview. The two directions shown from above can miss vertically. The first estimate uses a spherical eye model and an assumed optical-to-visual axis offset. The second uses head orientation, eye corners and iris position. The same corneal geometry places both markers on the reflection. The exact fixation is unknown. [Gaze methods and checks](https://github.com/bbbq0/Eyeballing/blob/intro-v3/docs/gaze.md).

The curved grid follows the package edges across 96 eye crops at 88 distinct times. Using the [phone width of 77.8 mm](https://support.apple.com/en-ie/111830) for scale assumes comparable distance and tilt. The illustrated frame gives about 57 × 96 mm. The median dimensions over three frames are 57 × 98 mm. Other packages can have similar proportions and shading. The image cannot confirm lettering, contents or brand.

The side view gives two possible directions from a single fitted iris. Seven of the eight traced building edges fit the second orientation better. That test compares the geometry of the reflected scene. It cannot establish the subject's actual point of attention. See [Nishino and Nayar on corneal imaging](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf#page=6).

Head orientation and corner positions were measured with MediaPipe Face Landmarker. The separate research model uses the [Columbia Gaze Data Set](https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/). Brian A. Smith, Qi Yin, Steven K. Feiner and Shree K. Nayar, [Gaze Locking: Passive Eye Contact Detection for Human–Object Interaction](https://cave.cs.columbia.edu/old/publications/pdfs/Smith_UIST13.pdf), UIST 2013, pp. 271–280. The dataset is for non-commercial use. No Columbia images or fitted weights are included in this release.
