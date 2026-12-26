# Eyeballing · Narration

[iPhone](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/Eyeballing-iPhone.mp4) · [Vertical](https://github.com/bbbq0/Eyeballing/releases/download/intro-v4/Eyeballing-Vertical.mp4) · [Credits](Credits.md)

## 00:00   The studio umbrella

See the white shape on the right? It's a studio umbrella. And there, in the middle, is the photographer.

## 00:07.5   Eyeballing

Eyeballing reconstructs the scene reflected in a person's eye.

## 00:12.5   Finding the iris center

First, find the center of the iris. A circle around the pupil clips the umbrella. Following the outer rim brings it back.

## 00:21.5   How a cornea reflects light

The cornea acts like a curved mirror. Light bounces off its surface into the camera. Knowing the curve lets us trace that path backwards.

## 00:31   From third person to first person

We undo the mirror reversal and project those rays onto a flat image. Watch the towers switch sides. Now we're looking out from the surface of the eye.

## 00:41   Tracking the iris centers

Even a tiny head movement shifts the whole image. Tracking the iris center and radius keeps the eye steady in the frame.

## 00:49.5   Smoothing with optical flow

The reflection itself can still move. Optical flow lines up nearby frames before averaging them. This smooths out noise while preserving moving edges.

## 01:00.5   Color and phone calibration

Next, we reduce the brown color cast and lift local contrast. Gradual adjustments keep the brightness from flickering. When a phone screen is visible, we can test sharpening against its reflected preview.

## 01:14.5   Reducing iris texture

As reflections move, the pattern underneath helps us estimate and subtract the iris.

## 01:20.42   Estimated lines of sight

The reflected phone helps us estimate each eye's line of sight.

## 01:25.5   Does it resemble a cigarette pack?

We fit the curved edges before combining ninety-six views. Using the phone for scale, the box looks about six centimeters wide and ten tall. Its size and blurred appearance resemble a cigarette pack.

## 01:38.5   Phone or pack?

Head pose and eye corners give us a second estimate. Both favor the phone.

## 01:45.5   Gaze in a side view

This oval fits two possible gaze directions. The castle walls look straighter in view B.

## 01:51.5   How refraction shifts the pupil

The pupil is an opening in the iris, just behind the clear cornea. Light from the edge of that opening bends as it leaves the eye. From the side, the pupil appears shifted. The reflection comes straight off the surface.

## 02:05   Eye corners and head pose

For each eye, we find the midpoint between its corners. We measure the offset to the iris center in units of iris radius. We also measure how the head turns, nods and tilts.

## 02:16.5   Mapping the estimated gaze

A model trained on known targets combines those measurements to estimate where each eye points. We map each direction onto the reflection. The two marks can drift apart.

## 02:27.5   A silhouette under the trees

Even in this wider portrait, both eyes show a silhouette under the trees.

## 02:34   A light in the courtyard

In this portrait, a bright circle and a vertical post appear beside a figure.

## 02:41   A wider selfie

Watch the bright rectangle move across the reflection.

## 02:46   A hand beside the phone

There’s a hand beside the phone. It could be holding a small box, or even another cigarette pack.

## 02:53   A figure in red

There's another person in this photograph. Look in both eyes. The same figure in red stands against the blue sky.
