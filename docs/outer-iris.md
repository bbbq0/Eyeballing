# Finding the outer iris

[Quick start](../README.md#quick-start) · [Video options](guide.md#optional-outer-iris-check) · [Still-image example](../examples/outer_iris.py)

The outer rim of the iris sets the scale of the corneal mirror. A circle around the pupil alone can exclude useful detail. In the comparisons below, orange marks the starting circle and mint marks the fitted circle. The two projections use the same 170° horizontal field of view, an 11:7 aspect ratio and a fixed display gamma of 0.78. The camera image keeps its original orientation. The projections undo the mirror reversal.

## Sample 13

![The orange circle clips a white reflector in the source eye. The last panel shows its canopy, central fixture and stand.](media/sample-13.jpg)

The camera image shows a white studio reflector on the right. In the middle panel only part of it appears at the left edge. The final panel shows the full bright patch. A long arc on the image right supported a larger circle. The opposite rim extends beyond the photograph, so its position is an estimate.

After [installation](../README.md#quick-start), save the [original 1200 × 864 photograph](https://upload.wikimedia.org/wikipedia/commons/6/65/Self_portrait_in_eye.jpg) as `eye.jpg`. From the repository root, run the following command.

```sh
python -m examples.outer_iris eye.jpg --circle 619 338 345 -o results/sample-13.jpg
```

The three numbers give an initial x coordinate, y coordinate and radius in source pixels. The example needs an approximate eye location and size. It uses the photograph at its original resolution and writes a new output file. The expected result is a `partial` fit near (526, 378) with a radius of 628 px. Use a fresh output name for another run.

For the coverage check, we marked the largest connected patch above grayscale level 145 inside a separate, manually estimated iris circle centered at (542, 340) with radius 600 px. We used eight-way pixel connectivity. This mask was used only for measurement. The initial projection included 27,383 of the marked 43,289 source pixels. The fitted projection included all 43,289. This measures framing. Saturated detail remains lost and the inferred rim may still be inaccurate.

*Source and adaptation license · [Self portrait in eye](https://commons.wikimedia.org/wiki/File:Self_portrait_in_eye.jpg) by Unununium272, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The comparison adds circle overlays, reprojection, shadow adjustment and labels.*

## Two visible arcs

![Casa Loma in an eye and two similar projected views using radii of 298 and 279 pixels.](media/castle.jpg)

In this photograph, the detector found an edge on both sides. The radius changed from 298 to about 279 px. The framing changes slightly. The towers near the edge remain stretched.

Save the [original 1224 × 816 photograph](https://upload.wikimedia.org/wikipedia/commons/e/e6/Castle_using_eye_for_wide_angle_lens.jpg) as `castle.jpg` and run the same example with its own initial circle.

```sh
python -m examples.outer_iris castle.jpg --circle 570 427 298 -o results/castle.jpg
```

*Source and adaptation license · [Through your eyes](https://commons.wikimedia.org/wiki/File:Castle_using_eye_for_wide_angle_lens.jpg) by D L (Diego Lapetina), [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The comparison adds circle overlays, reprojection, shadow adjustment and labels.*

## Other reflections

The next three pairs each come from one photograph. The original eye crop is on the left. The right panel uses a hand-selected direction, angle of view and rotation. These illustrate what the projection can reveal. The scene names come from the photographers’ captions.

### A camera in the park

![Camera lens, hands and grass visible in a single eye and its projection.](media/camera.jpg)

*Adapted from [Lens In The Eye](https://commons.wikimedia.org/wiki/File:Lens_In_The_Eye_%2823960325%29.jpeg) by Christopher Radlinger. Cropped, reprojected and labeled under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).*

### Humayun’s Tomb

![An oblique eye reflection shows the central dome and a row of arches.](media/tomb.jpg)

*Adapted from [Humayun’s Tomb Delhi](https://commons.wikimedia.org/wiki/File:Humayun%27s_Tomb_Delhi.jpg) by Ravimittalid. Cropped, reprojected and labeled under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).*

### Russian Chapel in Darmstadt

![The reflection shows the chapel roofline and spire under the eyelashes.](media/chapel.jpg)

*Adapted from [Darmstadt Russian Chapel](https://commons.wikimedia.org/wiki/File:Darmstadt_Russian_Chapel.jpg) by Khzimmer. Cropped, reprojected and labeled under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

### Both eyes in Tears of Steel

![Five frames with both camera crops, independent projections and the regions accepted by the stereo matcher.](media/steel.jpg)

The [stereo matcher](stereo.md) accepted some overlap in all 23 consecutive frames from 9218 through 9240. Median matched area was 33% of the central iris region. The bright patches persist while the objects remain indistinct. The test used manually initialized positions. Each row shows two eyes at the same instant. Black regions in the last panel include rejected matches.

*Adapted from [Tears of Steel](https://commons.wikimedia.org/wiki/File:Tears_of_Steel_in_4k_-_Official_Blender_Foundation_release.webm) © Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). [4K frames](https://media.xiph.org/tearsofsteel/) were cropped, reprojected, aligned, masked and labeled.*

## What the tests showed

The still-image check started from approximate eye circles in 64 examples. It changed 57 of 95 eye estimates, including the partial fit in sample 13. It kept the other 38. A change alone says nothing about accuracy.

| Source | Examples | Eye crops | Two arcs | Partial rim | Original retained |
|---|---:|---:|---:|---:|---:|
| Macro photographs | 13 | 13 | 7 | 1 | 5 |
| Commercial film stills | 24 | 29 | 8 | 0 | 21 |
| Tears of Steel | 27 | 53 | 41 | 0 | 12 |

On 25 visually checked eyes, median absolute radius error relative to rough visual references moved from 1.62% to 1.91%. With the starting radii deliberately reduced to 58% of their original values, the algorithm brought 10 of 25 within 10% of the reference on both radius and center distance. Both errors were normalized by the reference radius.

These are exploratory checks on development examples. There are related shots and consecutive frames. The references are approximate, so the small median difference does not establish an accuracy gain. Across 23 consecutive frames, estimating each eye independently on every frame increased the standard deviation of the radius from 0.88 to 1.29 px for one eye and from 0.53 to 0.67 px for the other.

**The video check remains opt-in.** It runs once at acquisition and rejects partial fits, small changes and circles that the tracker cannot support. In a separate check of all 31 paired examples, the video rules kept all 62 starting circles. The synthetic tests cover a case where both initial circles follow the pupil and the larger rims are recovered. See the [usage guide](guide.md#optional-outer-iris-check) and [regression tests](../tests/test_outer.py).

The licenses above apply to the individual images and their adaptations. The offline tests use synthetic inputs and require no photo downloads.
