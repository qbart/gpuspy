cmake_minimum_required(VERSION 3.20)
project(gpuspy LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Slang: the compiler and reflection API. Set SLANG_ROOT to the SDK directory.
find_package(slang REQUIRED CONFIG HINTS "$ENV{SLANG_ROOT}")

# Vulkan: headers and volk from the Vulkan SDK. volk loads libvulkan.so.1 at
# run time, so no loader development package is needed.
if(NOT DEFINED ENV{VULKAN_SDK})
    message(FATAL_ERROR "VULKAN_SDK is not set")
endif()
set(VULKAN_INCLUDE "$ENV{VULKAN_SDK}/include")

add_library(gpuspy_core STATIC
    src/shader.cpp
    src/gpu.cpp
    src/renderer.cpp
    src/mesh.cpp
    src/mesh_file.cpp
    src/project.cpp
    src/capture.cpp
    src/filewatch.cpp
    src/session.cpp
    src/third_party.cpp
    "${VULKAN_INCLUDE}/volk/volk.c"
)
target_include_directories(gpuspy_core PUBLIC src)
target_include_directories(gpuspy_core SYSTEM PUBLIC "${VULKAN_INCLUDE}" third_party)
target_compile_definitions(gpuspy_core PUBLIC VK_NO_PROTOTYPES
    PRIVATE GPUSPY_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
target_link_libraries(gpuspy_core PUBLIC slang::slang ${CMAKE_DL_LIBS})
# `VkFoo info{VK_STRUCTURE_TYPE_FOO};` is the normal way to start a Vulkan struct.
target_compile_options(gpuspy_core PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

add_executable(gpuspy src/main.cpp)
target_link_libraries(gpuspy PRIVATE gpuspy_core)
target_compile_options(gpuspy PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

# The preview window (`gpuspy view`) needs GLFW; everything else builds without
# it. Dear ImGui comes with the sources, in third_party/imgui.
find_package(glfw3 3.3 QUIET CONFIG HINTS "$ENV{GLFW_ROOT}")
if(glfw3_FOUND)
    add_library(imgui STATIC
        third_party/imgui/imgui.cpp
        third_party/imgui/imgui_draw.cpp
        third_party/imgui/imgui_tables.cpp
        third_party/imgui/imgui_widgets.cpp
        third_party/imgui/imgui_impl_glfw.cpp
        third_party/imgui/imgui_impl_vulkan.cpp
    )
    target_include_directories(imgui SYSTEM PUBLIC third_party/imgui)
    # Dear ImGui calls Vulkan through volk, like the rest of gpuspy.
    target_compile_definitions(imgui PUBLIC
        IMGUI_IMPL_VULKAN_USE_VOLK
        "IMGUI_IMPL_VULKAN_VOLK_FILENAME=<volk/volk.h>"
        IMGUI_DISABLE_OBSOLETE_FUNCTIONS
        IMGUI_DISABLE_DEMO_WINDOWS
        GLFW_INCLUDE_NONE)
    target_link_libraries(imgui PUBLIC gpuspy_core glfw)

    target_sources(gpuspy PRIVATE src/view.cpp)
    target_compile_definitions(gpuspy PRIVATE GPUSPY_HAS_VIEW)
    target_link_libraries(gpuspy PRIVATE imgui)
    message(STATUS "preview window: on (GLFW ${glfw3_VERSION})")
else()
    message(STATUS "preview window: off. GLFW was not found; install it (libglfw3-dev) or set "
                   "GLFW_ROOT to build 'gpuspy view'.")
endif()
