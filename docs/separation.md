# Experimental iris separation

Run from the project root in the Python environment used by the [quick start](../README.md).

```sh
python -m eyepov closeup.mov --projection rectilinear --separate-iris -o results/with_filter.mp4
python -m eyepov closeup.mov --projection rectilinear -o results/standard.mp4
```

This switch is off by default and works with the burst engine. It estimates the diffuse appearance of each eye and reduces its contribution before the reflected rays are mapped into the output. Compare the same frame in the two files. Look for a feature visible in the recorded eye, in both views and at more than one time. A sharper edge in the processed file alone is weak evidence.

## How it works

1. The original tracker finds and centers each iris. An optional check compares the dark centers of both eyes with the first five jointly accepted frames. A large simultaneous rise in brightness marks a possible closure and interrupts fusion. This check assumes the initial reference shows open eyes. A change of lighting can also trigger it.
2. Split each track into continuous runs and blocks of roughly 1.5 seconds. Sample up to eleven centered eye crops per block on a common scale. Use the lower brightness quartile, choosing all three channels from the same sample at each location. This favors the underlying iris where a bright reflection has moved.
3. Look for a circular intensity step with support on both sides of the pupil. In approximate linear RGB, estimate the background from robust values around concentric rings. Let the brightness vary along radial fibers. Give more weight to fine structure where the registered samples change in brightness. This is a proxy for motion. Exposure and registration errors can also cause variation.
4. Limit the pupil model to a dark floor. Soften the subtraction near the outer iris, reduce unreliable chroma and blend adjacent accepted models over a few frames. Apply the estimate to the fused camera samples before projection and display grading. The phone calibration still uses the unmodified preview observations.
5. The JSON report contains `iris_closure_veto` and `iris_separation`. Block frame numbers use the original video, with an exclusive stop. In each block `reason` identifies a fitted model (`estimated`), a smooth background correction (`shading only`) or why subtraction was skipped. A weak pupil boundary can support the shading fallback only in sufficiently dark, variable-intensity multi-frame inputs. Eyes under 25 pixels in radius skip subtraction.

For one centered RGB image with a known iris radius, use the Python API. The image should be a floating-point array in [0, 1]. The caller supplies a centered crop with margin around the iris.

```python
from eyepov.separation import fit

model = fit([rgb], radius=radius_in_pixels)
reflection = model.subtract(rgb, radius_in_pixels)
print(model.report)
```

## Research basis and limits

[Wang et al., ICCV 2005](https://www.microsoft.com/en-us/research/publication/separating-reflections-in-human-iris-images-for-illumination-estimation/) use iris chromaticity, radial texture and corresponding light sources in two eyes. The [full paper](https://static.aminer.org/pdf/PDF/000/293/852/separating_reflections_in_human_iris_images_for_illumination_estimation.pdf) discusses limitations with dim reflections and saturation. Here the two eyes have separate background models.

[Du et al., 2024](https://pubmed.ncbi.nlm.nih.gov/38824787/) describe aligning multiple iris observations to find complementary regions. This implementation uses the existing tracker and robust temporal statistics. [Alzayer et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Alzayer_Seeing_the_World_through_Your_Eyes_CVPR_2024_paper.pdf) describe a shared iris appearance model, a rotational prior and the risk of absorbing stationary scene details. The CPU filter here approximates ring consistency with explicit statistics and performs no neural scene fitting.

These data do not uniquely determine the two layers. A static screen can disappear into the estimated background. The algorithm can retain fibers, eyelid edges and lashes, exaggerate local contrast or change colors. Saturated pixels cannot supply their original color. Always retain the original video and an unfiltered run.
