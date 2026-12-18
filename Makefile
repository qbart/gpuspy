# Release build of gpuspy, copied to ~/bin.
#
#   make            build build-release/gpuspy and copy it to ~/bin/gpuspy
#   make build      build only
#   make deps       build only the bundled GLFW (third_party/glfw), ahead of the rest
#   make clean      delete build-release
#   make release VERSION=v1.2.3
#                   tag this commit v1.2.3 and push it, and the tag, to main on
#                   every remote. On GitHub the tag starts the release workflow,
#                   which builds gpuspy for Linux, Windows and macOS and puts
#                   the archives on a release (.github/workflows/release.yml).
#   make package    such an archive for this machine, in dist/ (scripts/package.sh)
#
# SLANG_ROOT and VULKAN_SDK must be set (see README.md). The binary keeps the
# path of this source tree's shaders/ directory, so do not move the tree after
# building.

BUILD_DIR := build-release
BIN_DIR   ?= $(HOME)/bin

# What `gpuspy --version` says: the tag, or how far past it this tree is.
GPUSPY_VERSION := $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)

.PHONY: all configure deps build install clean release package

all: install

configure:
	cmake -S . -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPUSPY_VERSION=$(GPUSPY_VERSION)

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

# The tag is made only when everything before it holds, and it is pushed
# together with the commit it is on. A remote that refuses does not stop the
# others; the tag then stays, and what is left to push is said.
release:
	@test -n "$(VERSION)" || { echo "usage: make release VERSION=v1.2.3"; exit 1; }
	@echo "$(VERSION)" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+$$' || { echo "VERSION has to look like v1.2.3, not '$(VERSION)'"; exit 1; }
	@test -z "$$(git status --porcelain)" || { echo "there are changes that are not committed; commit them first"; exit 1; }
	@! git rev-parse -q --verify "refs/tags/$(VERSION)" >/dev/null || { echo "the tag $(VERSION) is already there"; exit 1; }
	@test -n "$$(git remote)" || { echo "there is no remote to push to"; exit 1; }
	git tag -a $(VERSION) -m "$(VERSION)"
	@failed=""; \
	for remote in $$(git remote); do \
	    echo "pushing main and $(VERSION) to $$remote"; \
	    git push $$remote HEAD:refs/heads/main refs/tags/$(VERSION) || failed="$$failed $$remote"; \
	done; \
	if [ -n "$$failed" ]; then \
	    echo "$(VERSION) is tagged here but was not pushed to:$$failed"; \
	    echo "when that is put right: git push <remote> HEAD:refs/heads/main refs/tags/$(VERSION)"; \
	    exit 1; \
	fi
	@echo "$(VERSION) is on: $$(git remote | tr '\n' ' ')"

package:
	bash scripts/package.sh $(GPUSPY_VERSION) dist
