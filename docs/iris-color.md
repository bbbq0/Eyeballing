# Separating iris color in a photograph

[Setup](../README.md#quick-start) · [Example program](../examples/iris_color.py) · [Color filter](../eyepov/iris_color.py) · [Offline tests](../tests/test_iris_color.py)

The same pixel can contain light from the iris and a reflection of the scene. This experimental still-image tool compares the original projection, [standard iris subtraction](separation.md) and an estimate based on iris color. Each may preserve different details. Video processing defaults are unchanged.

## Sample 12A

![Three projections of a brown eye with a camera lens over the pupil. The lower row shows four renderings of the same curved inscription, with the digits clearest under local contrast.](media/iris-lens.jpg)

Part of the dark circle belongs to the reflected camera. The letters on the upper right stand out after filtering. On the lower rim, subtraction makes some of the numbers harder to see. The fourth strip uses local contrast to bring out strokes already visible in the first strip. The inscription appears to read **5.4–17.3 mm 1:2.8–5.1**. This is a visual reading of one photograph. Contrast enhancement also brings out iris fibers and sensor noise.

*Source and adaptation license · [High-Resolution Iris Picture](https://commons.wikimedia.org/wiki/File:High-Resolution_Iris_Picture.jpg) by jakemaheu, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The comparison crops, reverses, reprojects, filters and labels the photograph and straightens the lower lens rim.*

Save the [original 2048 × 1536 image](https://upload.wikimedia.org/wikipedia/commons/3/3d/High-Resolution_Iris_Picture.jpg) as `iris.jpg`. After installing the project, run this command from the repository root.

```sh
python -m examples.iris_color iris.jpg --circle 1153 595 468 --arc 450 302 107 152 -o results/iris-lens.jpg
```

- `--circle X Y R` is an approximate iris center and radius in original image pixels. The [outer rim check](outer-iris.md) refines it before the comparison. Use the original dimensions when repeating a sample.
- `--arc X Y INNER OUTER` adds a local contrast view and four straightened strips. I chose the lens center and radii manually on the **880 × 560 projection**. The numbers are specific to this lens. Omit this option for a general comparison.
- Use a fresh output path ending in `.png` or `.jpg`. The command never replaces an existing file. It reports when a filter has left the image unchanged.

To measure a different arc, save the full projection first. This also gives access to the separate views before they are resized for the comparison.

```python
import cv2
from examples.iris_color import project_views

rgb = cv2.cvtColor(cv2.imread("iris.jpg"), cv2.COLOR_BGR2RGB)
views, standard, color = project_views(rgb, (1153, 595, 468), detail=True)
print(standard, color)
for name, image in zip(("projection", "standard", "color", "detail"), views):
    cv2.imwrite(f"{name}.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
```

## Sample 13A

![The white studio reflector stays bright while the brown iris fades. The camera and hand in the center remain dark.](media/iris-portrait.jpg)

The [wider boundary](outer-iris.md#sample-13) puts the entire reflector in the frame. The color estimate reduces much of the surrounding brown while keeping the bright canopy. It cannot reveal detail hidden in the dark camera or clipped light.

*Adapted from [Self portrait in eye](https://commons.wikimedia.org/wiki/File:Self_portrait_in_eye.jpg) by Unununium272, with prior edge cleanup by Jaybear. Cropped, reversed, reprojected, filtered and labeled under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).*

Save the [original 1200 × 864 photograph](https://upload.wikimedia.org/wikipedia/commons/6/65/Self_portrait_in_eye.jpg) as `eye.jpg`.

```sh
python -m examples.iris_color eye.jpg --circle 619 338 345 -o results/iris-portrait.jpg
```

## Additional checks

The [radial lights in 10A](https://commons.wikimedia.org/wiki/File:Wonder_eye_%28original%29.jpg) by JalalV are part of the scene. The color filter preserved the spokes, although patches between them darkened. The standard model skipped this example because the pupil and iris overlapped in brightness. For [Casa Loma in 04A](https://commons.wikimedia.org/wiki/File:Castle_using_eye_for_wide_angle_lens.jpg) by D L, both filters skipped the image because the estimated pupil was too small. To try these cases, save their original files as `wonder.jpg` and `castle.jpg`.

```sh
python -m examples.iris_color wonder.jpg --circle 1490 1240 237 -o results/radial.jpg
python -m examples.iris_color castle.jpg --circle 570 427 298 -o results/castle.jpg
```

## When multiple frames are available

![Four centered crops of eye B, then frame 9227 in each eye with no subtraction, one-frame subtraction, a 23-frame fit and stereo adjustment. Bright shapes remain soft.](media/iris-motion.jpg)

This separate test used the existing [temporal filter](separation.md) and [two-eye matcher](stereo.md). We centered and scaled each iris over frames 9218–9240 of *Tears of Steel*, fit one background per eye and applied both estimates to frame 9227. The last column adds stereo alignment. The bright shapes remain blurry. No new object could be identified. The test did not use object-specific super-resolution.

*Adapted from [Tears of Steel](https://commons.wikimedia.org/wiki/File:Tears_of_Steel_in_4k_-_Official_Blender_Foundation_release.webm) © Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The [4K frames](https://media.xiph.org/tearsofsteel/) were cropped, aligned, reversed, reprojected, filtered and labeled.*

## How the color estimate works

For a centered square crop in floating-point RGB from 0 to 1, call `eyepov.iris_color.compare_iris(crop, radius)`. The radius is in crop pixels. Allow a margin around the full iris. The returned `standard` and `color` arrays use the input grid. Read `standard_reason` and `color_reason` for the status of each estimate.

1. Use the existing one-frame model to locate the pupil. A weak boundary, insufficient samples or an indistinct pigment color can prevent subtraction.
2. In approximate linear RGB, estimate the dominant color from lateral iris samples, excluding the darkest and brightest observations. Smooth nearby color estimates to account for variation across the iris.
3. Estimate how much light matches that color. Limit the amount subtracted in bright regions and fade it out toward the pupil center and the outer rim. The color filter preserves the central disk inside the pupil radius minus 8.5% of the iris radius.
4. The example maps all three results to the same 170° projection and applies the same 0.78 display exponent. The optional detail panel blends local differences from the original log luminance into shadows for inspection. That display step can change the pupil center.

The idea of using pigment color and handling the pupil separately draws on [Wang et al., ICCV 2005](https://www.microsoft.com/en-us/research/publication/separating-reflections-in-human-iris-images-for-illumination-estimation/). This implementation uses a single eye and favors neutral reflected light. A reflection the color of the iris can disappear. Contrasting colors may be exaggerated. Always check the source before interpreting a mark.
