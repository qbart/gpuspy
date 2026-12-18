#!/usr/bin/env bash
# Builds a release of gpuspy for the machine it runs on: a folder that runs
# wherever it is put, and an archive of it.
#
#   scripts/package.sh <version> [<output directory>]
#
# The release workflow (.github/workflows/release.yml) runs this on Linux, on
# Windows (in Git Bash) and on macOS; by hand it does the same. What gpuspy is
# built from and does not come with the sources is downloaded into
# <output>/deps: Slang, the Vulkan headers, volk, and on macOS MoltenVK. So
# all that has to be installed is a C++ compiler, CMake, git and curl.
#
# The result is <output>/gpuspy-<version>-<system>.tar.gz (.zip on Windows).
set -euo pipefail

version=${1:?usage: scripts/package.sh <version> [<output directory>]}
out=${2:-dist}

SLANG_VERSION=${SLANG_VERSION:-2026.22}
VULKAN_TAG=${VULKAN_TAG:-vulkan-sdk-1.4.363.0} # of Vulkan-Headers and of volk
MOLTENVK_VERSION=${MOLTENVK_VERSION:-v1.4.2}

case "$(uname -s)" in
    Linux) os=linux ;;
    Darwin) os=macos ;;
    MINGW* | MSYS* | CYGWIN*) os=windows ;;
    *) echo "package.sh: there is no release for $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
    x86_64 | amd64) arch=x86_64; slang_arch=x86_64 ;;
    arm64 | aarch64) arch=arm64; slang_arch=aarch64 ;;
    *) echo "package.sh: there is no release for $(uname -m)" >&2; exit 1 ;;
esac
name=gpuspy-$version-$os-$arch

# CMake on Windows wants D:/a/b, where Git Bash has /d/a/b.
native() {
    if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s\n' "$1"; fi
}

source=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
deps=$out/deps
mkdir -p "$deps"

fetch() { # <url> <file>
    echo "package.sh: downloading $1"
    curl -fsSL --retry 3 -o "$2" "$1"
}

if [ ! -d "$deps/slang" ]; then
    fetch "https://github.com/shader-slang/slang/releases/download/v$SLANG_VERSION/slang-$SLANG_VERSION-$os-$slang_arch.tar.gz" \
        "$deps/slang.tar.gz"
    mkdir -p "$deps/slang.part"
    tar -xzf "$deps/slang.tar.gz" -C "$deps/slang.part"
    mv "$deps/slang.part" "$deps/slang"
fi

# The headers and volk laid out as the Vulkan SDK has them, which is what
# CMakeLists.txt reads: include/vulkan, include/vk_video, include/volk.
if [ ! -d "$deps/vulkan" ]; then
    echo "package.sh: fetching the Vulkan headers and volk, $VULKAN_TAG"
    git -c advice.detachedHead=false clone -q --depth 1 --branch "$VULKAN_TAG" https://github.com/KhronosGroup/Vulkan-Headers "$deps/Vulkan-Headers"
    git -c advice.detachedHead=false clone -q --depth 1 --branch "$VULKAN_TAG" https://github.com/zeux/volk "$deps/volk"
    mkdir -p "$deps/vulkan.part/include/volk"
    cp -R "$deps/Vulkan-Headers/include/." "$deps/vulkan.part/include/"
    cp "$deps/volk/volk.h" "$deps/volk/volk.c" "$deps/vulkan.part/include/volk/"
    mv "$deps/vulkan.part" "$deps/vulkan"
fi

options=(-DCMAKE_BUILD_TYPE=Release "-DGPUSPY_VERSION=$version")
if [ "$os" = windows ]; then
    options+=(-A x64)
fi
if [ "$os" = macos ]; then
    if [ ! -d "$deps/moltenvk" ]; then
        fetch "https://github.com/KhronosGroup/MoltenVK/releases/download/$MOLTENVK_VERSION/MoltenVK-macos.tar" \
            "$deps/MoltenVK-macos.tar"
        mkdir -p "$deps/moltenvk.part"
        tar -xf "$deps/MoltenVK-macos.tar" -C "$deps/moltenvk.part"
        mv "$deps/moltenvk.part" "$deps/moltenvk"
    fi
    moltenvk=$deps/moltenvk/MoltenVK/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib
    [ -f "$moltenvk" ] || { echo "package.sh: libMoltenVK.dylib is not where it was expected: $moltenvk" >&2; exit 1; }
    # gpuspy itself asks for no more than this; Slang's library may ask for more.
    options+=("-DGPUSPY_MOLTENVK=$moltenvk" -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0)
fi

build=$out/build
SLANG_ROOT=$(native "$deps/slang") VULKAN_SDK=$(native "$deps/vulkan") \
    cmake -S "$(native "$source")" -B "$(native "$build")" "${options[@]}"
cmake --build "$(native "$build")" --config Release --parallel

folder=$out/$name
if [ -e "$folder" ]; then
    echo "package.sh: $folder is already there; delete it or give another output directory" >&2
    exit 1
fi
cmake --install "$(native "$build")" --config Release --prefix "$(native "$folder")"

if [ "$os" = macos ]; then
    cp "$deps/moltenvk/MoltenVK/LICENSE" "$folder/licenses/moltenvk.txt"
    # Installing rewrites where the program looks for its libraries, which
    # leaves the signature the linker gave it out of date.
    codesign --force --sign - "$folder/gpuspy"
fi

# It has to start, and to find its shaders and the Slang compiler, from where
# it now is. Neither of these needs a GPU.
(
    cd "$folder"
    ./gpuspy --version
    ./gpuspy inspect examples/transforms/transforms.json >/dev/null
)
echo "package.sh: $name starts and compiles a shader"

cd "$out"
if [ "$os" = windows ]; then
    archive=$name.zip
    cmake -E tar cf "$archive" --format=zip "$name"
else
    archive=$name.tar.gz
    tar -czf "$archive" "$name"
fi
echo "package.sh: wrote $out/$archive"
