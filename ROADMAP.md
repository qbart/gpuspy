# Roadmap

Things known to be worth doing, not yet done.

## Performance

- **Measure the preview window on a real GPU again.** The window no longer
  copies every watch to the CPU each frame: statistics and pictures are computed
  on the GPU (`src/inspect.cpp`, `shaders/gpuspy_inspect.slang`) and only the
  pixel under the mouse is read back. Before that change `examples/mesh`
  (512x512, five watches) took 9.2 ms per frame on an RTX 5090. The change was
  developed on a software renderer, so the new number is not known yet; the
  window shows it under "Loaded".
- **One submit per step.** Drawing a pass, its statistics, the pictures and the
  pixel under the mouse are each submitted and waited for separately. Recording
  a frame's work into one command buffer would save the waits in between.
- **Statistics rows.** The statistics shader writes one entry per image row and
  watch (96 bytes) and the CPU merges them. A second reduction step on the GPU
  would shrink that readback for tall images with many watches.
- `gpuspy run` and `gpuspy live` still read every pixel back, because they write
  every value to disk.
