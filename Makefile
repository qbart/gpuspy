# Release build of gpuspy, copied to ~/bin.
#
#   make            build build-release/gpuspy and copy it to ~/bin/gpuspy
#   make build      build only
#   make clean      delete build-release
#
# SLANG_ROOT and VULKAN_SDK must be set (see README.md). The binary keeps the
# path of this source tree's shaders/ directory, so do not move the tree after
# building.

BUILD_DIR := build-release
BIN_DIR   ?= $(HOME)/bin

# GLFW for the preview window: used only when no GLFW_ROOT is given and this
# directory exists. A system libglfw3-dev is found without it.
ifneq ($(wildcard $(HOME)/sdk/glfw),)
    GLFW_ROOT ?= $(HOME)/sdk/glfw
    export GLFW_ROOT
endif

.PHONY: release build install clean

release: install

build:
	cmake -S . -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD_DIR)

install: build
	install -D -m 755 $(BUILD_DIR)/gpuspy $(BIN_DIR)/gpuspy
	@echo "installed $(BIN_DIR)/gpuspy"

clean:
	rm -rf $(BUILD_DIR)
