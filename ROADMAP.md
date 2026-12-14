# Roadmap

Things known to be worth doing, not yet done.

## Performance

- **Watch readback on the CPU.** Every frame, every watch of every pass is
  copied back from the GPU (16 bytes of values and 4 of bookkeeping per pixel
  per watch) and its min, max, mean and NaN/Inf counts are computed on the CPU.
  `examples/mesh` (512x512, five watches, about 27 MB per frame) takes 9.2 ms
  per frame on an RTX 5090, nearly all of it this copy and the statistics. The
  cost grows with resolution and with the number of watches.
  - Compute the statistics on the GPU (a compute pass that reduces each watch
    layer) and read back only the few numbers per watch.
  - In the preview window, show watch pictures straight from the GPU images
    and read pixels back only for the pixel under the mouse.
  - Keep the full readback for `gpuspy run` and "Save capture", which write
    every value to disk.
