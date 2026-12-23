cmake_minimum_required(VERSION 3.20)
project(gpuspy LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# What `gpuspy --version` says. `make` passes what git describes the tree as,
# the release workflow the tag it builds.
set(GPUSPY_VERSION "dev" CACHE STRING "The version gpuspy reports")

# On Windows the C++ runtime is linked in, as Slang's library has it, so that
# a release needs nothing installed. This has to be set before any target.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

if(MSVC)
    # The sources are UTF-8, and use the C library as it is everywhere else.
    add_compile_options(/utf-8)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
    set(GPUSPY_WARNINGS "")
else()
    # `VkFoo info{VK_STRUCTURE_TYPE_FOO};` is the normal way to start a Vulkan struct.
    set(GPUSPY_WARNINGS -Wall -Wextra -Wno-missing-field-initializers)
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
    src/document.cpp
    src/editor.cpp
    src/platform.cpp
    src/third_party.cpp
    "${VULKAN_INCLUDE}/volk/volk.c"
)
target_include_directories(gpuspy_core PUBLIC src)
target_include_directories(gpuspy_core SYSTEM PUBLIC "${VULKAN_INCLUDE}" third_party)
target_include_directories(gpuspy_core SYSTEM PRIVATE "${GPUSPY_SLANG_INCLUDE}")
target_compile_definitions(gpuspy_core PUBLIC VK_NO_PROTOTYPES
    PRIVATE GPUSPY_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set_property(SOURCE src/platform.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS "GPUSPY_VERSION=\"${GPUSPY_VERSION}\"")
target_link_libraries(gpuspy_core PUBLIC slang::slang ${CMAKE_DL_LIBS})
target_compile_options(gpuspy_core PRIVATE ${GPUSPY_WARNINGS})

add_executable(gpuspy src/main.cpp)
target_link_libraries(gpuspy PRIVATE gpuspy_core)
target_compile_options(gpuspy PRIVATE ${GPUSPY_WARNINGS})

# The preview window (`gpuspy view`). GLFW and Dear ImGui come with the sources
# and are compiled in, so nothing has to be installed for it.
#
# On Linux GLFW is built for X11; on a Wayland desktop the window goes through
# XWayland. It compiles against the headers in third_party/x11-headers and
# loads the X11 libraries at run time, so no development packages are needed.
# On macOS it is built for Cocoa, against the system's frameworks, and on
# Windows for Win32.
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
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(glfw STATIC
        ${GLFW_COMMON}
        ${GLFW_SRC}/posix_module.c
        ${GLFW_SRC}/posix_thread.c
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
        ${GLFW_SRC}/posix_module.c
        ${GLFW_SRC}/posix_thread.c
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
elseif(WIN32)
    add_library(glfw STATIC
        ${GLFW_COMMON}
        ${GLFW_SRC}/win32_module.c
        ${GLFW_SRC}/win32_thread.c
        ${GLFW_SRC}/win32_time.c
        ${GLFW_SRC}/win32_init.c
        ${GLFW_SRC}/win32_joystick.c
        ${GLFW_SRC}/win32_monitor.c
        ${GLFW_SRC}/win32_window.c
        ${GLFW_SRC}/wgl_context.c
    )
    target_compile_definitions(glfw PRIVATE _GLFW_WIN32 UNICODE _UNICODE)
    target_link_libraries(glfw PRIVATE gdi32)
    set(GPUSPY_VIEW ON)
    message(STATUS "preview window: on (GLFW 3.4 from third_party, Win32)")
endif()
if(TARGET glfw)
    set_target_properties(glfw PROPERTIES C_STANDARD 99)
    target_include_directories(glfw SYSTEM PUBLIC third_party/glfw/include)
    if(NOT WIN32)
        find_package(Threads REQUIRED)
        target_link_libraries(glfw PRIVATE Threads::Threads ${CMAKE_DL_LIBS} m)
    endif()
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

# A release: `cmake --install <build> --prefix <folder>` makes a folder that
# runs wherever it is put, with gpuspy, its shaders, the examples and the Slang
# compiler's libraries in it. gpuspy looks for shaders/ next to itself first
# (see shaderDirectory()). Of Slang it takes the compiler and what that loads
# for SPIR-V; not slang-llvm, which is only for running shaders on the CPU.
install(TARGETS gpuspy RUNTIME DESTINATION .)
install(DIRECTORY shaders examples DESTINATION . PATTERN "gpuspy-out" EXCLUDE)
install(FILES README.md DESTINATION .)
install(DIRECTORY docs DESTINATION .)

get_target_property(GPUSPY_SLANG_LIBRARY slang::slang IMPORTED_LOCATION_RELEASE)
if(NOT GPUSPY_SLANG_LIBRARY)
    get_target_property(GPUSPY_SLANG_LIBRARY slang::slang IMPORTED_LOCATION)
endif()
if(GPUSPY_SLANG_LIBRARY)
    get_filename_component(GPUSPY_SLANG_LIBRARY "${GPUSPY_SLANG_LIBRARY}" REALPATH)
    get_filename_component(GPUSPY_SLANG_DIR "${GPUSPY_SLANG_LIBRARY}" DIRECTORY)
    file(GLOB GPUSPY_SLANG_FOUND
        "${GPUSPY_SLANG_DIR}/*slang-compiler*"
        "${GPUSPY_SLANG_DIR}/*slang-glslang*"
        "${GPUSPY_SLANG_DIR}/*slang-glsl-module*")
    # The files themselves, under the names they are loaded by: not the links
    # to them that a package has for linking.
    set(GPUSPY_SLANG_RUNTIME "")
    foreach(file ${GPUSPY_SLANG_FOUND})
        if(NOT IS_SYMLINK "${file}" AND NOT IS_DIRECTORY "${file}")
            list(APPEND GPUSPY_SLANG_RUNTIME "${file}")
        endif()
    endforeach()
    if(WIN32)
        install(FILES ${GPUSPY_SLANG_RUNTIME} DESTINATION .)
    else()
        install(FILES ${GPUSPY_SLANG_RUNTIME} DESTINATION lib)
    endif()
    get_filename_component(GPUSPY_SLANG_PREFIX "${GPUSPY_SLANG_DIR}" DIRECTORY)
    if(EXISTS "${GPUSPY_SLANG_PREFIX}/LICENSE")
        install(FILES "${GPUSPY_SLANG_PREFIX}/LICENSE" DESTINATION licenses RENAME slang.txt)
    endif()
    if(EXISTS "${GPUSPY_SLANG_PREFIX}/third-party-notices")
        install(DIRECTORY "${GPUSPY_SLANG_PREFIX}/third-party-notices/" DESTINATION licenses/slang-third-party)
    endif()
else()
    message(STATUS "install: the Slang library was not found; a release will be without it")
endif()
install(FILES third_party/glfw/LICENSE.md DESTINATION licenses RENAME glfw.md)
install(FILES third_party/imgui/LICENSE.txt DESTINATION licenses RENAME imgui.txt)
install(FILES third_party/NOTICES.md DESTINATION licenses RENAME README.md)

# The installed program finds the libraries in lib/ next to itself.
if(APPLE)
    set_target_properties(gpuspy PROPERTIES INSTALL_RPATH "@executable_path/lib")
elseif(NOT WIN32)
    set_target_properties(gpuspy PROPERTIES INSTALL_RPATH "$ORIGIN/lib")
endif()

# A Mac has no Vulkan of its own. Given the path of libMoltenVK.dylib, a
# release brings it along in lib/, and gpuspy loads it when the system has no
# Vulkan library (see loadVulkan()).
set(GPUSPY_MOLTENVK "" CACHE FILEPATH "libMoltenVK.dylib to put into a release for macOS")
if(APPLE AND GPUSPY_MOLTENVK)
    install(FILES "${GPUSPY_MOLTENVK}" DESTINATION lib)
endif()
