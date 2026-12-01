# HDR Topical Beach in WebGPU

Make an HDR example Tropical Beach in WebGPU. It should show a coastline
with a beautiful sky on some tropical island. Search for "tropical
beach" for examples.

Every part of it should be proceduraly generated. The mountains, the
trees, the sand, the rocks, the flowers, all textures, the ocean.
It should look AAA Game quality or better. The clock should take about
3 minutes to show a 24 hours cycle, sunrise, noon, sunset, night.

The sun should be very bright (HDR) with bloom.
The ocean should reflect the sky.
The sand should be white and wet near the water.
Trees should be palm trees.
Flowers should be tropical flowers.
The mountains should be in the background and be rocky

* No libraries. Use direct WebGPU
* use the latest compatible TypeScript and GTS for linting
* use esbuild to build
* use puppeteer to test (no arguments needed on MacOS)
* have a github action to publish to gh-pages
* Fallback to SDR if HDR is not supported
* Monitor if HDR becomes available (switching from external SDR monitor
  to built in HDR monitor for example).
* Use WebGPU best practices
  * create pipelines early asynchronously then do other work
    and later wait for the pipelines to be ready.
  * Try to never create resources in the render loop.
  * If large buffers need to updated by the CPU, keep pre-mapped buffers
    around and once submitted, add a promise to remap them.
  * Add a label to every WebGPU resource so errors will mention them.
  * use the uncapturederror event surface WebGPU errors.
  * Do as much work on the GPU as possible.

Consider always rendering HDR (rgba16float) and only tonemapping at the
very end when SDR? Then you can capture the texture before
the tonemapping step for testing HDR even when on a machine that does
not support HDR display. As it is, the canvas API, while it supports
HDR backends, the functions for capturing (toDataURL and toBlob) do
not support HDR capture.

Consider using separate agents.

1. Writes the code
2. Art Directs the scene
3. Judges if the image is photo-realistic / AAA game quality

Iterate until the judge declares it 9 of 10 or better.
