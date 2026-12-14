# Roadmap

Things known to be worth doing, not yet done.

## Performance

- **Find out where the remaining frame time goes.** The window no longer copies
  every watch to the CPU each frame: statistics and pictures are computed on
  the GPU (`src/inspect.cpp`, `shaders/gpuspy_inspect.slang`) and only the pixel
  under the mouse is read back. On an RTX 5090, `examples/mesh` (512x512, five
  watches) went from 9.2 ms to 4.6 ms per frame, with the pictures taking under
  0.1 ms. The 4.6 ms covers drawing the pass and its statistics and has not
  been broken down; the next item is the first suspect.
- **One submit per step.** Drawing a pass, its statistics, the pictures and the
  pixel under the mouse are each submitted and waited for separately. Recording
  a frame's work into one command buffer would save the waits in between.
- **Statistics rows.** The statistics shader writes one entry per image row and
  watch (96 bytes) and the CPU merges them. A second reduction step on the GPU
  would shrink that readback for tall images with many watches.
- `gpuspy run` and `gpuspy live` still read every pixel back, because they write
  every value to disk.
