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

# The folder slang.h is in. A Slang package does not always name it: the one
# that comes with the Vulkan SDK keeps its headers in include/slang.
get_target_property(SLANG_PACKAGE_INCLUDES slang::slang INTERFACE_INCLUDE_DIRECTORIES)
if(NOT SLANG_PACKAGE_INCLUDES)
    set(SLANG_PACKAGE_INCLUDES "")
endif()
find_path(GPUSPY_SLANG_INCLUDE slang.h
    HINTS ${SLANG_PACKAGE_INCLUDES} "$ENV{SLANG_ROOT}/include" "${VULKAN_INCLUDE}"
    PATH_SUFFIXES slang
    NO_DEFAULT_PATH)
if(NOT GPUSPY_SLANG_INCLUDE)
    message(FATAL_ERROR "slang.h was not found next to the Slang package; set SLANG_ROOT to the Slang SDK")
endif()
message(STATUS "slang.h: ${GPUSPY_SLANG_INCLUDE}")

add_library(gpuspy_core STATIC
    src/shader.cpp
    src/gpu.cpp
    src/renderer.cpp
    src/rays.cpp
    src/buffers.cpp
    src/mesh.cpp
    src/mesh_file.cpp
    src/formula.cpp
    src/project.cpp
    src/capture.cpp
    src/filewatch.cpp
    src/inspect.cpp
    src/session.cpp
    src/third_party.cpp
    "${VULKAN_INCLUDE}/volk/volk.c"
)
target_include_directories(gpuspy_core PUBLIC src)
target_include_directories(gpuspy_core SYSTEM PUBLIC "${VULKAN_INCLUDE}" third_party)
target_include_directories(gpuspy_core SYSTEM PRIVATE "${GPUSPY_SLANG_INCLUDE}")
target_compile_definitions(gpuspy_core PUBLIC VK_NO_PROTOTYPES
    PRIVATE GPUSPY_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
target_link_libraries(gpuspy_core PUBLIC slang::slang ${CMAKE_DL_LIBS})
# `VkFoo info{VK_STRUCTURE_TYPE_FOO};` is the normal way to start a Vulkan struct.
target_compile_options(gpuspy_core PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

add_executable(gpuspy src/main.cpp)
target_link_libraries(gpuspy PRIVATE gpuspy_core)
target_compile_options(gpuspy PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

# The preview window (`gpuspy view`). GLFW and Dear ImGui come with the sources
# and are compiled in, so nothing has to be installed for it.
#
# On Linux GLFW is built for X11; on a Wayland desktop the window goes through
# XWayland. It compiles against the headers in third_party/x11-headers and
# loads the X11 libraries at run time, so no development packages are needed.
# On macOS it is built for Cocoa, against the system's frameworks.
# Elsewhere an installed GLFW is used if there is one (GLFW_ROOT can point at it).
set(GPUSPY_VIEW OFF)
set(GPUSPY_VIEW_DEFINES "")
set(GLFW_SRC third_party/glfw/src)
# What every build of the bundled GLFW has.
set(GLFW_COMMON
    ${GLFW_SRC}/context.c
    ${GLFW_SRC}/init.c
    ${GLFW_SRC}/input.c
    ${GLFW_SRC}/monitor.c
    ${GLFW_SRC}/platform.c
    ${GLFW_SRC}/vulkan.c
    ${GLFW_SRC}/window.c
    ${GLFW_SRC}/egl_context.c
    ${GLFW_SRC}/osmesa_context.c
    ${GLFW_SRC}/null_init.c
    ${GLFW_SRC}/null_monitor.c
    ${GLFW_SRC}/null_window.c
    ${GLFW_SRC}/null_joystick.c
    ${GLFW_SRC}/posix_module.c
    ${GLFW_SRC}/posix_thread.c
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(glfw STATIC
        ${GLFW_COMMON}
        ${GLFW_SRC}/posix_time.c
        ${GLFW_SRC}/posix_poll.c
        ${GLFW_SRC}/x11_init.c
        ${GLFW_SRC}/x11_monitor.c
        ${GLFW_SRC}/x11_window.c
        ${GLFW_SRC}/xkb_unicode.c
        ${GLFW_SRC}/glx_context.c
        ${GLFW_SRC}/linux_joystick.c
    )
    target_include_directories(glfw PRIVATE third_party/x11-headers)
    target_compile_definitions(glfw PRIVATE _GLFW_X11 _DEFAULT_SOURCE)
    # This GLFW has one backend, so Dear ImGui need not look for the others.
    set(GPUSPY_VIEW_DEFINES "IMGUI_IMPL_GLFW_DISABLE_X11=" "IMGUI_IMPL_GLFW_DISABLE_WAYLAND=")
    set(GPUSPY_VIEW ON)
    message(STATUS "preview window: on (GLFW 3.4 from third_party, X11)")
elseif(APPLE)
    enable_language(OBJC)
    add_library(glfw STATIC
        ${GLFW_COMMON}
        ${GLFW_SRC}/cocoa_time.c
        ${GLFW_SRC}/cocoa_init.m
        ${GLFW_SRC}/cocoa_joystick.m
        ${GLFW_SRC}/cocoa_monitor.m
        ${GLFW_SRC}/cocoa_window.m
        ${GLFW_SRC}/nsgl_context.m
    )
    target_compile_definitions(glfw PRIVATE _GLFW_COCOA)
    target_link_libraries(glfw PRIVATE "-framework Cocoa" "-framework IOKit" "-framework CoreFoundation")
    set(GPUSPY_VIEW ON)
    message(STATUS "preview window: on (GLFW 3.4 from third_party, Cocoa)")
endif()
if(TARGET glfw)
    set_target_properties(glfw PROPERTIES C_STANDARD 99)
    target_include_directories(glfw SYSTEM PUBLIC third_party/glfw/include)
    find_package(Threads REQUIRED)
    target_link_libraries(glfw PRIVATE Threads::Threads ${CMAKE_DL_LIBS} m)
else()
    find_package(glfw3 3.3 QUIET CONFIG HINTS "$ENV{GLFW_ROOT}")
    if(glfw3_FOUND)
        set(GPUSPY_VIEW ON)
        message(STATUS "preview window: on (GLFW ${glfw3_VERSION})")
    else()
        message(STATUS "preview window: off. GLFW was not found; install it or set GLFW_ROOT "
                       "to build 'gpuspy view'.")
    endif()
endif()

if(GPUSPY_VIEW)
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
        GLFW_INCLUDE_NONE
        PRIVATE ${GPUSPY_VIEW_DEFINES})
    target_link_libraries(imgui PUBLIC gpuspy_core glfw)

    target_sources(gpuspy PRIVATE src/view.cpp)
    target_compile_definitions(gpuspy PRIVATE GPUSPY_HAS_VIEW)
    target_link_libraries(gpuspy PRIVATE imgui)
endif()
