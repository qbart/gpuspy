# X11 headers

The X11 headers GLFW needs to compile, copied unchanged from the Ubuntu 24.04
development packages listed in `licenses/` (one licence file per package).
They are here so that building gpuspy needs no X11 development packages.

Only headers are needed: GLFW loads the X11 libraries when the program starts,
and those are present on any Linux desktop, including Wayland ones (XWayland).
