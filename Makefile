# Release build of gpuspy, copied to ~/bin.
#
#   make            build build-release/gpuspy and copy it to ~/bin/gpuspy
#   make build      build only
#   make deps       build only the bundled GLFW (third_party/glfw), ahead of the rest
#   make clean      delete build-release
#
# SLANG_ROOT and VULKAN_SDK must be set (see README.md). The binary keeps the
# path of this source tree's shaders/ directory, so do not move the tree after
# building.

BUILD_DIR := build-release
BIN_DIR   ?= $(HOME)/bin

.PHONY: release configure deps build install clean

release: install

configure:
	cmake -S . -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=Release

# GLFW comes with the sources (X11 on Linux, Cocoa on macOS), so there is
# nothing to download: this compiles it into $(BUILD_DIR)/libglfw.a, which
# `make build` then finds up to date.
deps: configure
	cmake --build $(BUILD_DIR) --target glfw

build: configure
	cmake --build $(BUILD_DIR)

install: build
	mkdir -p $(BIN_DIR)
	install -m 755 $(BUILD_DIR)/gpuspy $(BIN_DIR)/gpuspy
	@echo "installed $(BIN_DIR)/gpuspy"

clean:
	rm -rf $(BUILD_DIR)
