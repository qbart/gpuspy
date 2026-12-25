#include "view.h"
#include "editor.h"

#include "filewatch.h"
#include "platform.h"

#include <volk/volk.h>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>

namespace gpuspy {

namespace {

volatile std::sig_atomic_t stopRequested = 0;

// The images of the window and what is needed to draw one frame into them.
class Swapchain {
public:
    Swapchain(Gpu& gpu, VkSurfaceKHR surface) : gpu_(gpu), surface_(surface) {
        uint32_t count = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(gpu.physical, surface, &count, nullptr);
        std::vector<VkSurfaceFormatKHR> formats(count);
        vkGetPhysicalDeviceSurfaceFormatsKHR(gpu.physical, surface, &count, formats.data());
        if (formats.empty()) throw GpuError("the window offers no image format to draw into");
        // The interface writes sRGB-encoded colours as they are, so it wants a
        // format that stores bytes unchanged.
        surfaceFormat_ = formats[0];
        for (VkFormat wanted : {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM})
            for (auto& f : formats)
                if (f.format == wanted && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) surfaceFormat_ = f;
        format = surfaceFormat_.format;
    }

    ~Swapchain() {
        destroyImages();
        if (handle) vkDestroySwapchainKHR(gpu_.device, handle, nullptr);
    }

    // Creates the swapchain, or replaces it after the window changed size.
    // Returns false while the window has no area.
    bool resize(uint32_t width, uint32_t height) {
        VkSurfaceCapabilitiesKHR caps;
        check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_.physical, surface_, &caps),
              "reading the window's capabilities");
        VkExtent2D size = caps.currentExtent;
        if (size.width == UINT32_MAX) {
            size.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
            size.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        if (size.width == 0 || size.height == 0) return false;

        VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        info.surface = surface_;
        info.minImageCount = std::max(caps.minImageCount + 1, 3u);
        if (caps.maxImageCount && info.minImageCount > caps.maxImageCount) info.minImageCount = caps.maxImageCount;
        info.imageFormat = surfaceFormat_.format;
        info.imageColorSpace = surfaceFormat_.colorSpace;
        info.imageExtent = size;
        info.imageArrayLayers = 1;
        info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.preTransform = caps.currentTransform;
        info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        if (!(caps.supportedCompositeAlpha & info.compositeAlpha))
            for (uint32_t bit = 1; bit <= 8; bit <<= 1)
                if (caps.supportedCompositeAlpha & bit) {
                    info.compositeAlpha = (VkCompositeAlphaFlagBitsKHR)bit;
                    break;
                }
        info.presentMode = VK_PRESENT_MODE_FIFO_KHR; // always available; waits for the display
        info.clipped = VK_TRUE;
        info.oldSwapchain = handle;

        vkDeviceWaitIdle(gpu_.device);
        VkSwapchainKHR created = VK_NULL_HANDLE;
        check(vkCreateSwapchainKHR(gpu_.device, &info, nullptr, &created), "creating the window's swapchain");
        destroyImages();
        if (handle) vkDestroySwapchainKHR(gpu_.device, handle, nullptr);
        handle = created;
        extent = size;
        minImages = info.minImageCount;

        uint32_t count = 0;
        vkGetSwapchainImagesKHR(gpu_.device, handle, &count, nullptr);
        images.resize(count);
        vkGetSwapchainImagesKHR(gpu_.device, handle, &count, images.data());
        for (VkImage image : images) {
            VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            view.image = image;
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = format;
            view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            views.push_back(VK_NULL_HANDLE);
            check(vkCreateImageView(gpu_.device, &view, nullptr, &views.back()), "creating a window image view");
            VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            rendered.push_back(VK_NULL_HANDLE);
            check(vkCreateSemaphore(gpu_.device, &semaphore, nullptr, &rendered.back()), "creating a semaphore");
        }
        return true;
    }

    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    uint32_t minImages = 2;
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkSemaphore> rendered; // per image: signalled when it is ready to present

private:
    void destroyImages() {
        for (VkImageView view : views) vkDestroyImageView(gpu_.device, view, nullptr);
        for (VkSemaphore semaphore : rendered) vkDestroySemaphore(gpu_.device, semaphore, nullptr);
        views.clear();
        rendered.clear();
        images.clear();
    }

    Gpu& gpu_;
    VkSurfaceKHR surface_;
    VkSurfaceFormatKHR surfaceFormat_{};
};

// An 8-bit RGBA image the interface can draw, filled from CPU memory.
struct Picture {
    Image image; // written on the GPU by the inspector
    VkDescriptorSet set = VK_NULL_HANDLE;

    ImTextureRef ref() const { return ImTextureRef((ImTextureID)set); }
};

// One thing that can be looked at: a pass's colour output or one of its watches.
struct Tile {
    size_t pass = 0;
    int watch = -1;  // index into the pass's watches, -1 for the colour output
    std::string key; // stays the same across reloads, to keep the selection
    std::string name;
    Picture picture;
    float range[2] = {0, 1}; // watches: the values shown as black and white
    bool stale = true;       // the picture is older than the frame
    double refreshed = -1;
    // The picture to make next time a frame is drawn in the window.
    bool due = false;
    Inspector::Preview job;
};

// How a watch's values are mapped to brightness.
enum class RangeMode : int { Auto, MinMax, Fixed };
struct RangeChoice {
    RangeMode mode = RangeMode::Auto;
    float fixed[2] = {0, 1};
};

std::string join(const float* v, uint32_t n, const char* format, const bool* valid = nullptr) {
    std::string out;
    char text[40];
    for (uint32_t i = 0; i < n; i++) {
        if (valid && !valid[i]) snprintf(text, sizeof text, "-");
        else snprintf(text, sizeof text, format, (double)v[i]);
        out += (i ? "  " : "") + std::string(text);
    }
    return out;
}

// A watched value at one pixel, written the way its type reads best.
// A monitor scale that can be used: some window systems report 0 or nonsense.
float saneScale(float scale) { return scale >= 0.5f && scale <= 4.0f ? scale : 1.0f; }

// Where the interface scale chosen with Ctrl + and Ctrl - is kept between
// runs: interface-scale in gpuspy's settings folder (see configDirectory()).
std::filesystem::path scaleFile() {
    const std::filesystem::path base = configDirectory();
    return base.empty() ? base : base / "interface-scale";
}

// Whether pictures are drawn as large as the canvas, see Viewer::fill_. Kept
// in a file next to the scale; without one they are.
std::filesystem::path fillFile() {
    const std::filesystem::path scale = scaleFile();
    return scale.empty() ? scale : scale.parent_path() / "fill-canvas";
}

bool savedFill() {
    const std::filesystem::path file = fillFile();
    int fill = 1;
    if (!file.empty()) {
        std::ifstream in(file);
        if (!(in >> fill)) fill = 1;
    }
    return fill != 0;
}

void saveFill(bool fill) {
    const std::filesystem::path file = fillFile();
    if (file.empty()) return;
    std::error_code failed;
    std::filesystem::create_directories(file.parent_path(), failed);
    std::ofstream out(file);
    out << (fill ? 1 : 0) << "\n";
}

// The saved scale, or 0 when there is none.
float savedScale() {
    const std::filesystem::path file = scaleFile();
    if (file.empty()) return 0;
    std::ifstream in(file);
    float scale = 0;
    if (!(in >> scale) || !(scale >= 0.25f && scale <= 8.0f)) return 0;
    return scale;
}

// Saves the scale; 0 removes the file. False when it could not be written,
// which costs nothing but the memory of the setting.
bool saveScale(float scale) {
    const std::filesystem::path file = scaleFile();
    if (file.empty()) return false;
    std::error_code failed;
    if (scale <= 0) {
        std::filesystem::remove(file, failed);
        return true;
    }
    std::filesystem::create_directories(file.parent_path(), failed);
    std::ofstream out(file);
    out << scale << "\n";
    out.close();
    return (bool)out;
}

// What the project file says about one pass, kept so that values edited in the
// window can be told apart from it, undone, and carried over a reload.
struct PassOriginal {
    Camera camera;
    Model model;
    std::map<std::string, std::vector<double>> constants; // by input path
};

bool same(const Camera& a, const Camera& b) {
    return a.target[0] == b.target[0] && a.target[1] == b.target[1] && a.target[2] == b.target[2] &&
           a.distance == b.distance && a.yaw == b.yaw && a.pitch == b.pitch && a.fov == b.fov &&
           a.nearPlane == b.nearPlane && a.farPlane == b.farPlane;
}

bool same(const Model& a, const Model& b) {
    return a.position[0] == b.position[0] && a.position[1] == b.position[1] && a.position[2] == b.position[2] &&
           a.rotate[0] == b.rotate[0] && a.rotate[1] == b.rotate[1] && a.rotate[2] == b.rotate[2] &&
           a.rotateY == b.rotateY && a.spinY == b.spinY && a.scale == b.scale && a.fit == b.fit;
}

std::vector<PassOriginal> originalsOf(const Session& session) {
    std::vector<PassOriginal> out(session.passes.size());
    for (size_t i = 0; i < out.size(); i++) {
        out[i].camera = session.project.passes[i].camera;
        out[i].model = session.project.passes[i].model;
        for (auto& source : session.passes[i].sources)
            if (source.constant()) out[i].constants[source.path] = source.numbers;
    }
    return out;
}

// Built-in values that do not depend on the camera or the model.
bool usesCamera(const std::string& builtin) {
    return builtin != "time" && builtin != "deltaTime" && builtin != "frame" && builtin != "resolution";
}

// A number as it would be written in a project file.
std::string jsonNumber(double v) {
    char text[40];
    snprintf(text, sizeof text, "%.6g", v);
    return text;
}

std::string jsonNumbers(const std::vector<double>& values) {
    if (values.size() == 1) return jsonNumber(values[0]);
    std::string out = "[";
    for (size_t i = 0; i < values.size(); i++) out += (i ? ", " : "") + jsonNumber(values[i]);
    return out + "]";
}

// The colour a "#rrggbb" input holds now: its linear numbers back as sRGB bytes.
HexColour hexOf(const std::vector<double>& linear) {
    HexColour out;
    out.hasAlpha = linear.size() == 4;
    for (size_t c = 0; c < linear.size() && c < 4; c++) {
        const double v = std::clamp(c < 3 ? linearToSrgb(linear[c]) : linear[c], 0.0, 1.0);
        out.rgba[c] = (uint8_t)std::lround(v * 255);
    }
    return out;
}

// Inputs that read as a colour get a colour picker next to their numbers.
bool looksLikeColour(const std::string& path) {
    std::string name = path.substr(path.find_last_of('.') + 1);
    for (char& c : name) c = (char)std::tolower((unsigned char)c);
    for (const char* word : {"color", "colour", "tint", "albedo", "emissive", "diffuse", "specular"})
        if (name.find(word) != std::string::npos) return true;
    return false;
}

std::string valueText(const WatchResult& watch, const float* v, int digits = 6) {
    std::string out;
    char text[40];
    for (uint32_t i = 0; i < watch.components; i++) {
        switch (watch.kind) {
        case WatchKind::Bool:
        case WatchKind::Trigger: snprintf(text, sizeof text, "%s", v[i] != 0 ? "true" : "false"); break;
        case WatchKind::Int:
        case WatchKind::Uint: snprintf(text, sizeof text, "%.0f", (double)v[i]); break;
        default:
            if (std::isnan(v[i])) snprintf(text, sizeof text, "NaN");
            else if (std::isinf(v[i])) snprintf(text, sizeof text, v[i] > 0 ? "Inf" : "-Inf");
            else snprintf(text, sizeof text, "%.*g", digits, (double)v[i]);
            break;
        }
        out += (i ? "  " : "") + std::string(text);
    }
    return out;
}

const char* formatName(ColorFormat format) {
    switch (format) {
    case ColorFormat::Rgba8: return "rgba8";
    case ColorFormat::Rgba32f: return "rgba32f";
    default: return "rgba8 sRGB";
    }
}

std::string canonical(const std::string& path) {
    std::error_code error;
    auto full = std::filesystem::weakly_canonical(path, error);
    return error ? path : full.string();
}

std::string clockText() {
    char text[16];
    std::time_t now = std::time(nullptr);
    std::strftime(text, sizeof text, "%H:%M:%S", std::localtime(&now));
    return text;
}

const ImU32 kBad = IM_COL32(255, 96, 220, 255);    // NaN and infinity
const ImU32 kFired = IM_COL32(255, 170, 60, 255);  // a trigger that fired
const ImU32 kError = IM_COL32(255, 110, 100, 255);
const ImU32 kStep = IM_COL32(120, 180, 255, 255);   // which step of its shader a shape is

class Viewer {
public:
    Viewer(Host& host, const ViewOptions& options) : host_(host), options_(options) {
        // GLFW gets the Vulkan library gpuspy itself found rather than
        // looking for one on its own, which on macOS can come out differently.
        if (loadVulkan() == VK_SUCCESS) glfwInitVulkanLoader(vkGetInstanceProcAddr);
        if (!glfwInit()) {
            const char* why = nullptr;
            glfwGetError(&why);
            throw std::runtime_error(std::string("cannot open a window: ") +
                                     (why ? why : "the window system did not start") +
                                     " ('gpuspy live' works without a display)");
        }
        try {
            create();
        } catch (...) {
            destroy();
            throw;
        }
    }

    ~Viewer() { destroy(); }

    int run();

private:
    void create();
    void destroy();
    float automaticScale() const { return std::min(monitorScale_, fitScale_); }
    void applyScale(float scale);
    void updateScale();

    Picture makePicture(uint32_t width, uint32_t height);
    void destroyPicture(Picture& picture);
    void destroyTiles();
    void buildTiles();

    const Watch* watchOf(const Tile& tile) const;
    void pollFiles(double now);
    void followCanvas(double now);
    bool wireShown(size_t pass) const;
    void applyWireframe();
    const Image* shapeOf(const Tile& tile) const;
    bool wantsShape(const Tile& tile) const;
    std::string stepOf(const Tile& tile) const;
    void followShapes();
    void reload(const std::vector<std::string>& changed);
    void renderFrame();
    void refreshPictures(double now);
    void saveCapture();
    void step(int by);
    void setPlaying(bool playing, double now);

    void ui();
    void toolbar();
    void tileList();
    void tileRow(size_t index);
    void centre();
    void canvas(Tile& tile, ImVec2 size);
    const PixelProbe& probeAt(size_t passIndex, int x, int y);
    void side();
    void inputsPanel(size_t passIndex);
    int cameraPassFor(size_t passIndex) const;
    void shareView(int passIndex);
    void zen();
    void addObject(size_t pass, const std::string& mesh);
    void objectRows(size_t pass);
    bool anyEdit() const;
    void resetEdits();
    void copyEdits();
    void saveEdits();
    ProjectEditor& editor();
    void readDocument();
    bool edit(const std::function<void()>& change);
    std::vector<PassSummary> summaries() const;
    Json inputValue(size_t passIndex, const std::string& input) const;
    std::string projectRelative(const std::string& path) const;
    std::unique_ptr<ShaderProgram> compileForEditor(const std::string& relative);
    std::string writeStarter(const std::string& passName, const std::string& kind);
    void passPanel(size_t passIndex);
    void inputRows(size_t passIndex, bool& changed);
    void addPassButton();
    void undoEdit();
    void keys();
    void drawFrame(ImDrawData* data);

    Tile* selected() {
        for (auto& tile : tiles_)
            if (tile.key == selectedKey_) return &tile;
        return tiles_.empty() ? nullptr : &tiles_[0];
    }

    Host& host_;
    ViewOptions options_;
    Gpu* gpu_ = nullptr;
    GLFWwindow* window_ = nullptr;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    std::unique_ptr<Swapchain> swapchain_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer commands_ = VK_NULL_HANDLE;
    VkFence frameDone_ = VK_NULL_HANDLE;
    VkSemaphore acquired_ = VK_NULL_HANDLE;
    bool rebuildSwapchain_ = false;
    bool imguiContext_ = false, imguiGlfw_ = false, imguiVulkan_ = false;
    // Size of the interface. monitorScale_ is what the window system reports;
    // scale_ is what is in use, which the user can override.
    float reportedScale_ = 1; // from the window system (Xft.dpi on X11)
    float densityScale_ = 1;  // guessed from the screen's pixel density; used when it reports 1
    int screenDpi_ = 0;
    float monitorScale_ = 1;  // the one of the two above that applies
    float fitScale_ = 8; // largest scale at which the layout fits the first window
    bool scaleSaved_ = false; // scale_ came from the settings file
    float scale_ = 1;
    bool scaleFromMonitor_ = true;
    float wantedScale_ = 0; // set by a key; applied between frames

    // The project as it last loaded, and what the last attempt said.
    std::unique_ptr<Session> session_;
    std::vector<PassOriginal> originals_; // one per pass, as the files had it
    std::vector<Tile> tiles_;
    std::string error_;                 // why the last load failed; empty when it worked
    std::vector<std::string> messages_; // what the last load reported
    std::string status_;
    bool statusIsError_ = false;
    FileWatcher watcher_;
    std::set<std::string> watched_;
    std::vector<std::string> pending_; // changed files waiting for a quiet moment
    double lastPoll_ = 0;

    // Playback.
    uint32_t frame_ = 0;
    bool playing_ = true;
    bool pauseOnTrigger_ = true;
    bool needRender_ = false;
    bool lastFired_ = false;
    double nextFrameAt_ = 0;
    RenderTiming timing_;      // of session_->render(), smoothed over the last frames
    bool timingStarted_ = false;
    // The pixel read back last, and what it was read from.
    PixelProbe probe_;
    size_t probePass_ = 0;
    int probeX_ = -1, probeY_ = -1;
    uint64_t probeSerial_ = 0;
    uint64_t probeAsked_ = UINT64_MAX; // the frame the interface last wanted a pixel of
    uint64_t renderSerial_ = 1; // goes up whenever the pictures on the GPU change
    std::vector<std::pair<uint32_t, std::string>> triggers_; // frames a CAPTURE_IF fired on

    // What is being looked at.
    std::string selectedKey_;
    std::map<std::string, RangeChoice> ranges_; // by tile key; absent means automatic
    // Fill: the final picture, and every pass of its size, is drawn as large
    // as the canvas rather than at the project's "size", which `gpuspy run`
    // keeps using.
    bool fill_ = savedFill();
    bool fillApplied_ = false;                  // what the session was loaded with
    uint32_t fillWidth_ = 0, fillHeight_ = 0;   // the size it was loaded with, 0 for the project's
    uint32_t canvasWidth_ = 0, canvasHeight_ = 0; // of the canvas in pixels, as last drawn
    double canvasSince_ = 0;                    // since when it has had that size
    std::vector<bool> filled_;                  // per pass: drawn at the canvas size
    // Wireframe: -1 as the project file says, else 0 or 1 for every pass that
    // draws a mesh other than the fullscreen triangle.
    int wire_ = -1;
    // Shapes: a watch shown as the mesh drawn where it puts it, rather than
    // as its values on the mesh as the shader drew it. By the key of the
    // tile, for those it was chosen for here; what the shader declares with
    // WATCH_SHAPE is a shape until told otherwise, any other watch is not.
    std::map<std::string, bool> shapeChoice_;
    float zoom_ = 1;      // window pixels per image pixel, as the picture fits the canvas
    // Zen: only the picture, over the whole window (Z).
    bool zen_ = false;
    double zenSince_ = 0;
    // The placement of an object of a "mesh" list as it is being dragged,
    // and after, until the reload that brings what was written to the file.
    std::string draftKey_;
    Model draft_;
    // The project file as the window's editor changes it (see editor.h).
    std::unique_ptr<ProjectEditor> editor_;
    std::optional<JsonText> document_; // as it was read last
    ProjectFiles files_;               // of its folder
    std::string afterReload_;          // the tile to select once the change has loaded
    std::string renaming_;             // the pass renameText_ is of
    char renameText_[64] = {};
    std::string typing_;               // the input a value is typed for
    char typed_[1024] = {};
    char newName_[64] = {};            // of the pass "Add a pass" makes
    int newKind_ = 0;                  // its shader: 0 new, drawing the mesh; 1 new, reading the pass before;
    int newShader_ = 0;                //   2 files_.shaders[newShader_]
    std::string newMesh_ = "sphere";
    bool dragged_ = false;
    bool hovering_ = false, pinned_ = false;
    int hoverX_ = 0, hoverY_ = 0, pinX_ = 0, pinY_ = 0;
};

void Viewer::create() {
    if (!glfwVulkanSupported()) throw std::runtime_error("cannot open a window: GLFW found no Vulkan loader");

    uint32_t extensionCount = 0;
    const char** extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
    if (!extensions) throw std::runtime_error("cannot open a window: Vulkan cannot draw to this window system");
    host_.gpuOptions.instanceExtensions.assign(extensions, extensions + extensionCount);
    host_.gpuOptions.canPresent = [](VkInstance instance, VkPhysicalDevice device, uint32_t family) {
        return glfwGetPhysicalDevicePresentationSupport(instance, device, family) == GLFW_TRUE;
    };
    gpu_ = &host_.device();
    Gpu& gpu = *gpu_;

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    std::string title = "gpuspy - " + std::filesystem::path(options_.project).filename().string();
    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    reportedScale_ = saneScale(ImGui_ImplGlfw_GetContentScaleForMonitor(monitor));
    // Not every desktop passes its scale on (X11 programs under some Wayland
    // compositors get 1 on a 4K screen), and at 1 the text is then a couple of
    // millimetres tall. So when nothing is reported, go by the pixel density.
    if (monitor) {
        int millimetres = 0, unused = 0;
        glfwGetMonitorPhysicalSize(monitor, &millimetres, &unused);
        const GLFWvidmode* mode = glfwGetVideoMode(monitor);
        if (mode && millimetres >= 100) {
            const float dpi = mode->width * 25.4f / millimetres;
            if (dpi >= 150 && dpi <= 500) {
                screenDpi_ = (int)std::lround(dpi);
                densityScale_ = std::min(2.5f, std::round(dpi / 96 * 4) / 4);
            }
        }
    }
    monitorScale_ = reportedScale_ != 1 ? reportedScale_ : densityScale_;
    // The window follows the monitor's scale but never exceeds the screen: a
    // desktop that reports a larger scale than it shows would otherwise get a
    // window whose toolbar and panels are off screen.
    int windowWidth = (int)(1440 * monitorScale_), windowHeight = (int)(900 * monitorScale_);
    int areaX = 0, areaY = 0, areaWidth = 0, areaHeight = 0;
    if (monitor) glfwGetMonitorWorkarea(monitor, &areaX, &areaY, &areaWidth, &areaHeight);
    if (areaWidth > 0 && areaHeight > 0) {
        windowWidth = std::min(windowWidth, std::max(640, (int)(areaWidth * 0.92f)));
        windowHeight = std::min(windowHeight, std::max(400, (int)(areaHeight * 0.88f)));
    }
    // If the window had to shrink, the screen is smaller than its scale
    // suggests; a smaller interface keeps the toolbar and panels in view.
    if (windowWidth < (int)(1440 * monitorScale_)) fitScale_ = std::max(1.0f, windowWidth / 1100.0f);
    window_ = glfwCreateWindow(windowWidth, windowHeight, title.c_str(), nullptr, nullptr);
    if (!window_) throw std::runtime_error("cannot open a window");
    check(glfwCreateWindowSurface(gpu.instance, window_, nullptr, &surface_), "creating the window surface");

    swapchain_ = std::make_unique<Swapchain>(gpu, surface_);
    int width = 0, height = 0;
    glfwGetFramebufferSize(window_, &width, &height);
    swapchain_->resize((uint32_t)width, (uint32_t)height);

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = gpu.queueFamily;
    check(vkCreateCommandPool(gpu.device, &poolInfo, nullptr, &pool_), "creating the command pool");
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = pool_;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(gpu.device, &allocate, &commands_), "allocating a command buffer");
    VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    check(vkCreateFence(gpu.device, &fence, nullptr, &frameDone_), "creating a fence");
    VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    check(vkCreateSemaphore(gpu.device, &semaphore, nullptr, &acquired_), "creating a semaphore");

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    imguiContext_ = true;
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr; // the layout is fixed; leave no settings file behind
    io.Fonts->AddFontDefaultVector();
    const float saved = options_.scale <= 0 ? savedScale() : 0;
    scaleFromMonitor_ = options_.scale <= 0 && saved <= 0;
    scaleSaved_ = saved > 0;
    applyScale(options_.scale > 0 ? options_.scale : saved > 0 ? saved : automaticScale());

    ImGui_ImplGlfw_InitForVulkan(window_, true);
    imguiGlfw_ = true;
    ImGui_ImplVulkan_InitInfo init{};
    init.ApiVersion = VK_API_VERSION_1_3;
    init.Instance = gpu.instance;
    init.PhysicalDevice = gpu.physical;
    init.Device = gpu.device;
    init.QueueFamily = gpu.queueFamily;
    init.Queue = gpu.queue;
    init.DescriptorPoolSize = 512; // one per picture, plus the font atlas
    init.MinImageCount = swapchain_->minImages;
    init.ImageCount = (uint32_t)swapchain_->images.size();
    init.UseDynamicRendering = true;
    init.PipelineInfoMain.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    init.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    init.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &swapchain_->format;
    init.CheckVkResultFn = [](VkResult result) { check(result, "drawing the interface"); };
    if (!ImGui_ImplVulkan_Init(&init)) throw GpuError("setting up the interface renderer failed");
    imguiVulkan_ = true;

    // Scaling goes wrong in ways that cannot be seen from here, so say what was
    // decided and how to change it.
    int framebufferWidth = 0, framebufferHeight = 0;
    glfwGetWindowSize(window_, &windowWidth, &windowHeight);
    glfwGetFramebufferSize(window_, &framebufferWidth, &framebufferHeight);
    printf("window: %d x %d", windowWidth, windowHeight);
    if (framebufferWidth != windowWidth || framebufferHeight != windowHeight)
        printf(" (%d x %d pixels)", framebufferWidth, framebufferHeight);
    if (areaWidth > 0) printf(" on a %d x %d screen", areaWidth, areaHeight);
    printf(", interface scale %.3g", scale_);
    if (scaleSaved_) printf(" (saved from last time; the desktop reports %.3g)\n", reportedScale_);
    else if (!scaleFromMonitor_) printf(" (from --scale; the desktop reports %.3g)\n", reportedScale_);
    else if (scale_ < monitorScale_) printf(" (the screen suggests %.3g; reduced to fit it)\n", monitorScale_);
    else if (reportedScale_ == 1 && densityScale_ != 1)
        printf(" (guessed from the screen's %d dpi; the desktop reports 1)\n", screenDpi_);
    else printf(" (from the desktop)\n");
    printf("        Ctrl + and Ctrl - change the scale and it is remembered; Ctrl 0 resets it\n");
}

// Rebuilds the style for one scale. ImGui can only scale a style up from its
// current sizes, so each change starts again from the defaults.
void Viewer::applyScale(float scale) {
    scale_ = std::clamp(scale, 0.25f, 8.0f);
    ImGuiStyle style;
    ImGui::StyleColorsDark(&style);
    // The accent is #982f2e. Every blue of the default dark style takes its hue,
    // and keeps how light and how saturated it was next to the other blues, so
    // the main blue becomes exactly the accent and the dim ones stay dim.
    const ImVec4 accent(0x98 / 255.0f, 0x2f / 255.0f, 0x2e / 255.0f, 1.0f);
    float accentHue, accentSaturation, accentValue;
    ImGui::ColorConvertRGBtoHSV(accent.x, accent.y, accent.z, accentHue, accentSaturation, accentValue);
    for (ImVec4& colour : style.Colors) {
        float hue, saturation, value;
        ImGui::ColorConvertRGBtoHSV(colour.x, colour.y, colour.z, hue, saturation, value);
        if (saturation < 0.25f || hue < 0.50f || hue > 0.72f) continue; // greys and non-blues stay
        // 0.735 and 0.98 are the saturation and value of the default blue.
        ImGui::ColorConvertHSVtoRGB(accentHue, std::min(1.0f, saturation * accentSaturation / 0.735f),
                                    std::min(1.0f, value * accentValue / 0.98f), colour.x, colour.y, colour.z);
    }
    // The default style shows its bright blue at 40% for buttons and at full
    // strength when hovered. The accent is darker, so at 40% it would be nearly
    // black: buttons get it almost solid and lighter shades say "hovered" and
    // "pressed".
    auto shade = [&](float lightness, float alpha) {
        return ImVec4(std::min(1.0f, accent.x * lightness), std::min(1.0f, accent.y * lightness),
                      std::min(1.0f, accent.z * lightness), alpha);
    };
    style.Colors[ImGuiCol_Button] = shade(1.0f, 0.90f);
    style.Colors[ImGuiCol_ButtonHovered] = shade(1.25f, 1.0f);
    style.Colors[ImGuiCol_ButtonActive] = shade(1.5f, 1.0f);
    style.Colors[ImGuiCol_Header] = shade(1.0f, 0.55f); // the selected row
    style.Colors[ImGuiCol_HeaderHovered] = shade(1.0f, 0.70f);
    style.Colors[ImGuiCol_HeaderActive] = shade(1.0f, 0.85f);
    style.Colors[ImGuiCol_FrameBgHovered] = shade(1.0f, 0.40f);
    style.Colors[ImGuiCol_FrameBgActive] = shade(1.0f, 0.67f);
    style.Colors[ImGuiCol_SliderGrab] = shade(1.25f, 1.0f);
    style.Colors[ImGuiCol_SliderGrabActive] = shade(1.5f, 1.0f);
    // A tick in the accent itself would not show on the accent-tinted box.
    style.Colors[ImGuiCol_CheckMark] = ImVec4(0.96f, 0.80f, 0.79f, 1.0f);
    style.FrameRounding = style.GrabRounding = style.ChildRounding = 3;
    style.WindowBorderSize = 0;
    style.FontSizeBase = 15;
    style.ScaleAllSizes(scale_);
    style.FontScaleDpi = scale_;
    ImGui::GetStyle() = style;
}

// Runs between frames: takes a scale asked for with the keyboard, or follows
// the monitor when the window moves to one with another scale.
void Viewer::updateScale() {
    if (wantedScale_ > 0) {
        applyScale(wantedScale_);
        scaleFromMonitor_ = false;
    } else if (wantedScale_ < 0) {
        scaleFromMonitor_ = true;
        applyScale(automaticScale());
    }
    if (wantedScale_ != 0) {
        // The choice is kept for the next run; resetting forgets it.
        const bool kept = saveScale(scaleFromMonitor_ ? 0 : scale_);
        char text[96];
        snprintf(text, sizeof text, "interface scale %.3g%s", scale_,
                 scaleFromMonitor_ ? " (automatic)" : kept ? " (remembered)" : "");
        status_ = text;
        statusIsError_ = false;
        wantedScale_ = 0;
    }
    const float reported = saneScale(ImGui_ImplGlfw_GetContentScaleForWindow(window_));
    if (reported != reportedScale_) {
        reportedScale_ = reported;
        monitorScale_ = reportedScale_ != 1 ? reportedScale_ : densityScale_;
        if (scaleFromMonitor_) applyScale(automaticScale());
    }
}

void Viewer::destroy() {
    if (gpu_ && gpu_->device) vkDeviceWaitIdle(gpu_->device);
    destroyTiles();
    session_.reset();
    if (imguiVulkan_) ImGui_ImplVulkan_Shutdown();
    if (imguiGlfw_) ImGui_ImplGlfw_Shutdown();
    if (imguiContext_) ImGui::DestroyContext();
    imguiVulkan_ = imguiGlfw_ = imguiContext_ = false;
    if (gpu_ && gpu_->device) {
        if (acquired_) vkDestroySemaphore(gpu_->device, acquired_, nullptr);
        if (frameDone_) vkDestroyFence(gpu_->device, frameDone_, nullptr);
        if (pool_) vkDestroyCommandPool(gpu_->device, pool_, nullptr);
        acquired_ = VK_NULL_HANDLE, frameDone_ = VK_NULL_HANDLE, pool_ = VK_NULL_HANDLE;
    }
    swapchain_.reset();
    if (surface_) vkDestroySurfaceKHR(gpu_->instance, surface_, nullptr);
    surface_ = VK_NULL_HANDLE;
    // The device has to go before the window system it presents to.
    host_.inspector.reset();
    host_.gpu.reset();
    gpu_ = nullptr;
    if (window_) glfwDestroyWindow(window_);
    window_ = nullptr;
    glfwTerminate();
}

Picture Viewer::makePicture(uint32_t width, uint32_t height) {
    Picture picture;
    picture.image = gpu_->createImage(width, height, 1, VK_FORMAT_R8G8B8A8_UNORM, Inspector::pictureUsage(),
                                      VK_IMAGE_ASPECT_COLOR_BIT, false);
    // Give it a defined layout and content before the first draw.
    gpu_->submit([&](VkCommandBuffer cmd) {
        transition(cmd, picture.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue clear{};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, picture.image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
        transition(cmd, picture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
    picture.set = ImGui_ImplVulkan_AddTexture(picture.image.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return picture;
}

void Viewer::destroyPicture(Picture& picture) {
    if (picture.set) ImGui_ImplVulkan_RemoveTexture(picture.set);
    gpu_->destroy(picture.image);
    picture.set = VK_NULL_HANDLE;
}

void Viewer::destroyTiles() {
    if (tiles_.empty()) return;
    vkDeviceWaitIdle(gpu_->device); // the last frame drawn may still be using them
    for (auto& tile : tiles_) destroyPicture(tile.picture);
    tiles_.clear();
}

void Viewer::buildTiles() {
    const size_t limit = 400; // pictures the interface has descriptors for
    for (size_t p = 0; p < session_->passes.size(); p++) {
        const SessionPass& pass = session_->passes[p];
        const std::string prefix = pass.pass->name + "/";
        const uint32_t width = pass.pass->render.width, height = pass.pass->render.height;

        Tile color;
        color.pass = p;
        color.key = prefix + "color";
        color.name = "color";
        color.picture = makePicture(width, height);
        tiles_.push_back(std::move(color));

        // Two watches with the same text are told apart by their order.
        std::map<std::string, int> seen;
        const auto& watches = pass.renderer->program().watches;
        // The watches of each stage are listed together, in the order the
        // stages run; within a stage, in the order of the code.
        // By the first stage a watch is in; one that is in two comes after
        // those that are only in the first.
        auto rank = [](const Watch& w) {
            uint32_t first = 0;
            while (first < (uint32_t)Stage::Count && !(w.stages & (1u << first))) first++;
            return first * 2 + ((w.stages & (w.stages - 1)) ? 1 : 0);
        };
        std::vector<size_t> order(watches.size());
        for (size_t w = 0; w < order.size(); w++) order[w] = w;
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return rank(watches[a]) < rank(watches[b]); });
        for (size_t at = 0; at < order.size() && tiles_.size() < limit; at++) {
            const size_t w = order[at];
            Tile tile;
            tile.pass = p;
            tile.watch = (int)w;
            tile.name = watches[w].name;
            std::string id = (watches[w].trigger ? "if:" : "watch:") + watches[w].name;
            tile.key = prefix + id + "#" + std::to_string(seen[id]++);
            tile.picture = makePicture(width, height);
            tiles_.push_back(std::move(tile));
        }
    }
}

void Viewer::pollFiles(double now) {
    if (now - lastPoll_ < 0.05) return;
    lastPoll_ = now;
    std::vector<std::string> changed = watcher_.poll();
    if (!changed.empty()) {
        // Editors often write a file in several steps; wait until it is quiet.
        for (auto& file : changed)
            if (std::find(pending_.begin(), pending_.end(), file) == pending_.end()) pending_.push_back(file);
    } else if (!pending_.empty()) {
        std::vector<std::string> files = std::move(pending_);
        pending_.clear();
        reload(files);
    }
}

// Loads the project. When that fails the previous session stays on screen.
// Whether a pass draws the edges of its triangles, by the project file or by
// the switch in the window.
bool Viewer::wireShown(size_t index) const {
    const Pass& pass = *session_->passes[index].pass;
    const bool fullscreen = pass.meshFile.empty() && pass.shape.shape == "fullscreen";
    return wire_ < 0 || fullscreen ? pass.render.wireframe : wire_ == 1;
}

// The picture of the mesh drawn where a tile's watch puts it, if the frame
// drawn last has one and the watch turned out to be a position.
// What a WATCH_SHAPE is in the order of its shader: "step 2 of 3  ·
// transforms.slang:45". The steps of a pass are its WATCH_SHAPEs in the order
// of their lines; the file is the pass's shader, which is where a watch is
// unless it is in a file that one includes. Empty for any other picture.
std::string Viewer::stepOf(const Tile& tile) const {
    if (!session_ || tile.watch < 0) return {};
    const SessionPass& pass = session_->passes[tile.pass];
    const auto& watches = pass.renderer->program().watches;
    if ((size_t)tile.watch >= watches.size() || !watches[(size_t)tile.watch].shape) return {};
    const Watch& mine = watches[(size_t)tile.watch];
    int step = 1, steps = 0;
    for (size_t i = 0; i < watches.size(); i++) {
        if (!watches[i].shape) continue;
        steps++;
        if (watches[i].line < mine.line || (watches[i].line == mine.line && i < (size_t)tile.watch)) step++;
    }
    return "step " + std::to_string(step) + " of " + std::to_string(steps) + "  \xc2\xb7  " +
           std::filesystem::path(pass.pass->shader).filename().string() + ":" + std::to_string(mine.line);
}

// Whether a watch is shown as a shape, as far as the choice goes: whether it
// can be is for shapeOf() and Session::shapesOf() to say.
bool Viewer::wantsShape(const Tile& tile) const {
    if (!session_ || tile.watch < 0) return false;
    auto chosen = shapeChoice_.find(tile.key);
    if (chosen != shapeChoice_.end()) return chosen->second;
    const auto& watches = session_->passes[tile.pass].renderer->program().watches;
    return (size_t)tile.watch < watches.size() && watches[(size_t)tile.watch].shape;
}

const Image* Viewer::shapeOf(const Tile& tile) const {
    if (!session_) return nullptr;
    const SessionPass& pass = session_->passes[tile.pass];
    if (tile.watch < 0) {
        // The colour stays what the shader draws while the pass is drawn as
        // the shape of the selected watch.
        for (size_t i = 0; pass.shape >= 0 && i < pass.renderer->shapeViewCount(); i++)
            if (pass.renderer->shapeViewWatch(i) == Renderer::kAsDrawn) return &pass.renderer->shapeViewImage(i);
        return nullptr;
    }
    if ((size_t)tile.watch >= pass.frame.watches.size() || !wantsShape(tile)) return nullptr;
    const WatchResult& seen = pass.frame.watches[(size_t)tile.watch];
    if (seen.kind != WatchKind::Float || seen.components < 2) return nullptr;
    for (size_t i = 0; i < pass.renderer->shapeViewCount(); i++)
        if (pass.renderer->shapeViewWatch(i) == (size_t)tile.watch) return &pass.renderer->shapeViewImage(i);
    return nullptr;
}

// The pass of the selected picture is drawn as that picture's shape, so that
// the mouse reads the watches at the points of the shape. Every other pass,
// and that one when another picture is selected, is drawn as its project
// file says.
void Viewer::followShapes() {
    if (!session_) return;
    const Tile* current = selected();
    for (size_t p = 0; p < session_->passes.size(); p++) {
        SessionPass& pass = session_->passes[p];
        const auto& watches = pass.renderer->program().watches;
        // A picture of its shape for every watch that is shown as one.
        std::vector<size_t> views;
        for (auto& tile : tiles_)
            if (tile.pass == p && wantsShape(tile)) views.push_back((size_t)tile.watch);
        std::sort(views.begin(), views.end());
        if (views != pass.shapeViews) {
            pass.shapeViews = views;
            needRender_ = true;
        }
        std::string want = pass.pass->shapeWatch;
        if (current && current->pass == p && wantsShape(*current))
            for (size_t watch : session_->shapesOf(p))
                if (watch == (size_t)current->watch) want = watches[watch].name;
        const std::string now = pass.shape >= 0 ? watches[(size_t)pass.shape].name : std::string();
        if (want == now) continue;
        try {
            session_->setShape(p, want);
        } catch (const std::exception&) {
            session_->setShape(p, "");
        }
        needRender_ = true;
    }
}

void Viewer::applyWireframe() {
    if (!session_) return;
    bool refused = false;
    for (size_t i = 0; i < session_->passes.size(); i++) {
        Renderer& renderer = *session_->passes[i].renderer;
        const bool want = wireShown(i);
        if (renderer.wireframe() != want && !renderer.setWireframe(want) && !renderer.program().grid())
            refused = true;
    }
    if (refused) {
        wire_ = -1;
        status_ = "this device cannot draw triangles as their edges";
        statusIsError_ = true;
    }
    needRender_ = true;
}

// Loads the project again when Fill is on and the canvas has a new size, once
// it has kept that size for a moment: a window being dragged larger passes
// through many sizes.
void Viewer::followCanvas(double now) {
    const bool sized = fill_ && canvasWidth_ && canvasHeight_ &&
                       (canvasWidth_ != fillWidth_ || canvasHeight_ != fillHeight_);
    if (fill_ == fillApplied_ && !sized) return;
    if (fill_ && now - canvasSince_ < 0.2) return;
    reload({});
}

void Viewer::reload(const std::vector<std::string>& changed) {
    std::string names;
    for (auto& file : changed)
        names += (names.empty() ? "" : ", ") + std::filesystem::path(file).filename().string();
    if (!changed.empty()) printf("\n---- %s  %s changed ----\n", clockText().c_str(), names.c_str());

    std::vector<std::string> files, messages;
    Reporter reporter;
    reporter.info = [&](const std::string& line) {
        printf("%s\n", line.c_str());
        if (!line.empty()) messages.push_back(line);
    };
    reporter.warning = [&](const std::string& text) {
        fprintf(stderr, "%s", text.c_str());
        messages.push_back(text);
    };

    // With Fill on, the passes that make the final picture are drawn at the
    // size of the canvas: the last pass and every pass the file gives its size.
    // A pass of 2, 4, 1/2, 1/4 or 1/8 times that size along both directions
    // (one drawn larger to be averaged down, a glow drawn smaller) keeps that
    // ratio to the canvas; any other size, such as a shadow map's, stays.
    const bool fill = fill_ && canvasWidth_ && canvasHeight_;
    const uint32_t fillWidth = fill ? canvasWidth_ : 0, fillHeight = fill ? canvasHeight_ : 0;
    fillApplied_ = fill_;
    fillWidth_ = fillWidth, fillHeight_ = fillHeight;
    std::vector<bool> filled;
    auto resize = [&](Project& project) {
        const uint32_t width = project.passes.back().render.width, height = project.passes.back().render.height;
        static const uint32_t kRatios[][2] = {{1, 1}, {2, 1}, {4, 1}, {1, 2}, {1, 4}, {1, 8}}; // times, divided by
        for (auto& pass : project.passes) {
            const uint32_t* ratio = nullptr;
            for (auto& r : kRatios)
                if (!ratio && (uint64_t)pass.render.width * r[1] == (uint64_t)width * r[0] &&
                    (uint64_t)pass.render.height * r[1] == (uint64_t)height * r[0])
                    ratio = r;
            filled.push_back(fill && ratio);
            if (filled.back()) {
                pass.render.width = std::max<uint32_t>(1, (uint32_t)((uint64_t)fillWidth * ratio[0] / ratio[1]));
                pass.render.height = std::max<uint32_t>(1, (uint32_t)((uint64_t)fillHeight * ratio[0] / ratio[1]));
            }
        }
    };

    auto started = std::chrono::steady_clock::now();
    std::unique_ptr<Session> fresh;
    std::string error;
    try {
        fresh = std::make_unique<Session>(host_, options_.project, 0, files, reporter, Readback::Summary, resize);
    } catch (const CompileError& e) {
        error = std::string("shader error:\n") + e.what();
    } catch (const std::exception& e) {
        error = std::string("error: ") + e.what();
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started)
                  .count();

    // A failed load may not have got as far as listing every file (a shader
    // that does not compile has no list of includes), so keep the old ones.
    if (fresh) watched_.clear();
    for (auto& file : files) watched_.insert(canonical(file));
    watcher_.setFiles({watched_.begin(), watched_.end()});

    error_ = error;
    statusIsError_ = !fresh;
    readDocument();
    if (!fresh) {
        fprintf(stderr, "%s\n", error.c_str());
        status_ = changed.empty() ? "could not load the project" : "reload failed at " + clockText();
        printf("failed in %lld ms; watching %zu files\n", (long long)ms, watcher_.size());
        fflush(stdout);
        return;
    }

    // Values edited in the window survive the reload, each for as long as the
    // file still says what it said when the value was edited. A value changed
    // in the file wins.
    std::vector<PassOriginal> originals = originalsOf(*fresh);
    bool kept = false;
    for (size_t i = 0; session_ && i < fresh->passes.size(); i++) {
        const Pass* before = session_->project.findPass(fresh->project.passes[i].name);
        if (!before) continue;
        const size_t j = (size_t)(before - session_->project.passes.data());
        Pass& pass = fresh->project.passes[i];
        if (same(originals_[j].camera, originals[i].camera) && !same(before->camera, pass.camera))
            pass.camera = before->camera, kept = true;
        if (same(originals_[j].model, originals[i].model) && !same(before->model, pass.model))
            pass.model = before->model, kept = true;
        for (auto& source : fresh->passes[i].sources) {
            if (!source.constant()) continue;
            auto was = originals_[j].constants.find(source.path);
            if (was == originals_[j].constants.end() || was->second != source.numbers) continue;
            for (auto& old : session_->passes[j].sources)
                if (old.constant() && old.path == source.path && old.numbers != source.numbers &&
                    old.numbers.size() == source.numbers.size())
                    source.numbers = old.numbers, kept = true;
        }
    }

    // What shapes are seen with stays too, as long as the file's camera does.
    for (size_t i = 0; session_ && i < fresh->passes.size(); i++) {
        Pass& pass = fresh->project.passes[i];
        const Pass* before = session_->project.findPass(pass.name);
        if (before && same(originals_[(size_t)(before - session_->project.passes.data())].camera, originals[i].camera))
            pass.shapeCamera = before->shapeCamera;
    }
    fresh->shapePictures = true;

    destroyTiles();
    vkDeviceWaitIdle(gpu_->device);
    session_ = std::move(fresh);
    renderSerial_++;
    timing_ = {};
    timingStarted_ = false;
    originals_ = std::move(originals);
    filled_ = std::move(filled);
    messages_ = std::move(messages);
    buildTiles();
    if (!afterReload_.empty()) {
        for (auto& tile : tiles_)
            if (tile.key == afterReload_) selectedKey_ = tile.key;
        afterReload_.clear();
    }
    if (session_->project.frames > 1) frame_ = std::min(frame_, session_->project.frames - 1);
    triggers_.clear();
    lastFired_ = false;
    needRender_ = true;
    status_ = (changed.empty() ? "loaded in " : "reloaded " + clockText() + " in ") + std::to_string(ms) + " ms";
    if (kept) status_ += ", values edited here kept";
    draftKey_.clear();
    applyWireframe();
    printf("%s in %lld ms; watching %zu files\n", changed.empty() ? "loaded" : "reloaded", (long long)ms,
           watcher_.size());
    fflush(stdout);
}

void Viewer::renderFrame() {
    needRender_ = false;
    std::string firedBy;
    // The pixel under the mouse is copied in the same submit as the frame.
    Renderer* probed = nullptr;
    if (probeAsked_ == renderSerial_ && probePass_ < session_->passes.size())
        probed = session_->passes[probePass_].renderer.get();
    std::function<void(VkCommandBuffer)> more;
    if (probed)
        more = [&](VkCommandBuffer cmd) {
            probed->copyPixel(cmd, (uint32_t)std::max(probeX_, 0), (uint32_t)std::max(probeY_, 0));
        };
    try {
        firedBy = session_->render(frame_, more);
        for (auto& pass : session_->passes)
            if (!pass.shapeProblem.empty() && !statusIsError_)
                status_ = pass.shapeProblem + "; the mesh is drawn where the shader puts it";
    } catch (const std::exception& e) {
        error_ = std::string("error while rendering: ") + e.what();
        fprintf(stderr, "%s\n", error_.c_str());
        playing_ = false;
        return;
    }
    timing_.blend(session_->timing, timingStarted_ ? 0.1 : 1.0);
    timingStarted_ = true;
    renderSerial_++;
    if (probed) {
        probe_ = probed->pixel();
        probeSerial_ = renderSerial_;
    }
    for (auto& tile : tiles_) tile.stale = true;

    if (!firedBy.empty()) {
        auto at = std::lower_bound(triggers_.begin(), triggers_.end(), frame_,
                                   [](const auto& entry, uint32_t frame) { return entry.first < frame; });
        if ((at == triggers_.end() || at->first != frame_) && triggers_.size() < 256)
            triggers_.insert(at, {frame_, firedBy});
        // Stop on the first frame of a run of triggered frames, not on each.
        if (playing_ && pauseOnTrigger_ && !lastFired_) {
            playing_ = false;
            status_ = "paused: " + firedBy + " fired on frame " + std::to_string(frame_);
            statusIsError_ = false;
        }
    }
    lastFired_ = !firedBy.empty();
}

// Brings pictures up to date with the frame. The selected one follows every
// frame; the small ones in the list follow a few times a second while playing.
//
// This decides which pictures are due and how; drawFrame() has them made on
// the GPU, from the images the passes drew into, as part of the window's own
// frame. No pixel comes to the CPU for them and nothing waits for them.
void Viewer::refreshPictures(double now) {
    const Tile* current = selected();
    for (auto& tile : tiles_) {
        if (!tile.stale) continue;
        if (playing_ && &tile != current && now - tile.refreshed < 0.25) continue;
        const SessionPass& pass = session_->passes[tile.pass];
        Inspector::Preview& job = tile.job;
        job.renderer = pass.renderer.get();
        job.layer = tile.watch;
        job.picture = &tile.picture.image;
        job.source = shapeOf(tile);
        if (job.source) {
            // The mesh where the watch puts it, as the fragment shader coloured it.
            job.layer = -1;
        } else if (tile.watch >= 0) {
            const WatchResult& watch = pass.frame.watches[tile.watch];
            const WatchStats& stats = pass.stats[tile.watch];
            auto choice = ranges_.find(tile.key);
            const RangeMode mode = choice == ranges_.end() ? RangeMode::Auto : choice->second.mode;
            if (mode == RangeMode::Fixed) {
                tile.range[0] = choice->second.fixed[0];
                tile.range[1] = choice->second.fixed[1];
            } else if (mode == RangeMode::MinMax) {
                bool any = false;
                for (uint32_t c = 0; c < std::min(watch.components, 3u); c++) {
                    if (!stats.finite[c]) continue;
                    tile.range[0] = any ? std::min(tile.range[0], stats.min[c]) : stats.min[c];
                    tile.range[1] = any ? std::max(tile.range[1], stats.max[c]) : stats.max[c];
                    any = true;
                }
                if (!any) tile.range[0] = 0, tile.range[1] = 1;
            } else {
                previewRange(watch, stats, tile.range);
            }
            // A range without width would divide by zero.
            if (!(tile.range[1] > tile.range[0]))
                tile.range[1] = tile.range[0] + std::max(1e-6f, std::fabs(tile.range[0]) * 1e-6f);
            job.range[0] = tile.range[0];
            job.range[1] = tile.range[1];
        }
        tile.stale = false;
        tile.refreshed = now;
        tile.due = true;
    }
}

// Writes the frame on screen the way `run` writes a capture.
void Viewer::saveCapture() {
    if (!session_) return;
    char name[64];
    snprintf(name, sizeof name, "saved_frame_%04u", frame_);
    std::filesystem::path dir = std::filesystem::path(options_.out) / name;
    try {
        // The window keeps the frame on the GPU; a capture needs every pixel.
        session_->readAll();
        for (auto& pass : session_->passes) {
            pass.info.reason = "saved from the preview window";
            writeCapture(session_->project.hasPassList ? (dir / pass.pass->name).string() : dir.string(),
                         pass.frame, pass.stats, pass.info);
        }
        status_ = "saved frame " + std::to_string(frame_) + " to " + dir.string();
        statusIsError_ = false;
    } catch (const std::exception& e) {
        status_ = std::string("could not save: ") + e.what();
        statusIsError_ = true;
    }
    printf("%s\n", status_.c_str());
    fflush(stdout);
}

void Viewer::step(int by) {
    if (!session_) return;
    const uint32_t frames = session_->project.frames;
    if (frames > 1) frame_ = (uint32_t)(((int64_t)frame_ + by) % frames + frames) % frames;
    else if (by > 0 || frame_ > 0) frame_ = (uint32_t)((int64_t)frame_ + by);
    needRender_ = true;
}

void Viewer::setPlaying(bool playing, double now) {
    playing_ = playing;
    nextFrameAt_ = now;
}

void Viewer::keys() {
    ImGuiIO& io = ImGui::GetIO();
    // Quits from anywhere, also while a number is being typed.
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Q)) glfwSetWindowShouldClose(window_, GLFW_TRUE);
    if (io.WantTextInput) return;
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z)) undoEdit();
    // The interface scale, like a browser's zoom. These work with nothing
    // loaded too. The change is applied before the next frame starts.
    if (io.KeyCtrl) {
        if (ImGui::IsKeyPressed(ImGuiKey_Equal) || ImGui::IsKeyPressed(ImGuiKey_KeypadAdd))
            wantedScale_ = std::min(scale_ * 1.1f, 8.0f);
        if (ImGui::IsKeyPressed(ImGuiKey_Minus) || ImGui::IsKeyPressed(ImGuiKey_KeypadSubtract))
            wantedScale_ = std::max(scale_ / 1.1f, 0.25f);
        if (ImGui::IsKeyPressed(ImGuiKey_0, false) || ImGui::IsKeyPressed(ImGuiKey_Keypad0, false))
            wantedScale_ = -1;
    }
    if (!session_) return;
    const double now = glfwGetTime();
    if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) setPlaying(!playing_, now);
    if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) playing_ = false, step(1);
    if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) playing_ = false, step(-1);
    if (ImGui::IsKeyPressed(ImGuiKey_Home, false)) frame_ = 0, needRender_ = true;
    if (ImGui::IsKeyPressed(ImGuiKey_Z, false) && !io.KeyCtrl && !io.KeySuper && !io.KeyAlt)
        zen_ = !zen_, zenSince_ = now;
    if (ImGui::IsKeyPressed(ImGuiKey_W, false) && session_) {
        const Tile* tile = selected();
        wire_ = tile && wireShown(tile->pass) ? 0 : 1;
        applyWireframe();
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        if (zen_) zen_ = false;
        else pinned_ = false;
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S)) saveCapture();
}

void Viewer::toolbar() {
    const double now = glfwGetTime();
    ImGui::BeginDisabled(!session_);
    if (ImGui::Button(playing_ ? "Pause" : "Play", ImVec2(64 * scale_, 0))) setPlaying(!playing_, now);
    ImGui::SetItemTooltip("Space");
    ImGui::SameLine();
    if (ImGui::Button("Restart")) frame_ = 0, needRender_ = true;
    ImGui::SetItemTooltip("Home");
    ImGui::SameLine();
    ImGui::PushItemFlag(ImGuiItemFlags_ButtonRepeat, true);
    if (ImGui::Button("<")) playing_ = false, step(-1);
    ImGui::SetItemTooltip("Previous frame (Left)");
    ImGui::SameLine();
    if (ImGui::Button(">")) playing_ = false, step(1);
    ImGui::SetItemTooltip("Next frame (Right)");
    ImGui::PopItemFlag();
    ImGui::SameLine();
    const uint32_t frames = session_ ? session_->project.frames : 1;
    if (frames > 1) {
        int value = (int)frame_;
        ImGui::SetNextItemWidth(280 * scale_);
        if (ImGui::SliderInt("##frame", &value, 0, (int)frames - 1, "frame %d")) {
            frame_ = (uint32_t)std::clamp(value, 0, (int)frames - 1);
            needRender_ = true;
        }
    } else {
        ImGui::AlignTextToFramePadding();
        ImGui::Text("frame %u", frame_);
    }
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::Text("t = %.3f s", session_ ? session_->timeOf(frame_).time : 0.0f);
    ImGui::SameLine(0, 18 * scale_);
    ImGui::Checkbox("Pause when a CAPTURE_IF fires", &pauseOnTrigger_);
    ImGui::SameLine(0, 18 * scale_);
    if (ImGui::Button("Save capture")) saveCapture();
    ImGui::SetItemTooltip("Writes this frame, with all its watches, to %s (Ctrl+S)", options_.out.c_str());
    ImGui::EndDisabled();
    if (editor_ && editor_->canUndo()) {
        ImGui::SameLine(0, 18 * scale_);
        if (ImGui::Button("Undo")) undoEdit();
        ImGui::SetItemTooltip("Puts the project file back as it was before the last change made here (Ctrl+Z)");
    }

    if (!status_.empty()) {
        ImGui::SameLine(0, 18 * scale_);
        ImGui::AlignTextToFramePadding();
        if (statusIsError_) ImGui::PushStyleColor(ImGuiCol_Text, kError);
        else ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextUnformatted(status_.c_str());
        ImGui::PopStyleColor();
    }
}

void Viewer::tileRow(size_t index) {
    Tile& tile = tiles_[index];
    const SessionPass& pass = session_->passes[tile.pass];
    const float line = ImGui::GetTextLineHeight();
    const float pad = 4 * scale_;
    const float rowHeight = line * 4 + pad * 2;
    const float thumb = rowHeight - pad * 2;

    ImGui::PushID((int)index);
    // A step of the shader says which one it is, above its picture.
    const std::string step = stepOf(tile);
    if (!step.empty()) {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad);
        ImGui::PushStyleColor(ImGuiCol_Text, kStep);
        ImGui::TextUnformatted(step.c_str());
        ImGui::PopStyleColor();
    }
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const Tile* current = selected();
    if (ImGui::Selectable("##tile", current == &tile, 0, ImVec2(0, rowHeight))) {
        selectedKey_ = tile.key;
        tile.stale = true; // show it at full rate from now on
    }
    ImDrawList* draw = ImGui::GetWindowDrawList();

    // The picture, fitted into a square.
    const float width = (float)tile.picture.image.width, height = (float)tile.picture.image.height;
    const float fit = thumb / std::max(width, height);
    const ImVec2 middle(at.x + pad + thumb / 2, at.y + pad + thumb / 2);
    const ImVec2 p0(std::floor(middle.x - width * fit / 2), std::floor(middle.y - height * fit / 2));
    const ImVec2 p1(p0.x + std::ceil(width * fit), p0.y + std::ceil(height * fit));
    draw->AddRectFilled(p0, p1, IM_COL32(24, 24, 28, 255));
    draw->AddImage(tile.picture.ref(), p0, p1);

    const ImU32 text = ImGui::GetColorU32(ImGuiCol_Text), dim = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const float x = at.x + pad * 3 + thumb;
    float y = at.y + pad;
    auto put = [&](ImU32 color, const std::string& what) {
        draw->AddText(ImVec2(x, y), color, what.c_str());
        y += line;
    };

    if (tile.watch < 0) {
        put(text, "color");
        put(dim, std::to_string(tile.picture.image.width) + " x " + std::to_string(tile.picture.image.height));
        put(dim, formatName(pass.renderer->settings().colorFormat));
    } else if ((size_t)tile.watch < pass.frame.watches.size()) {
        const WatchResult& watch = pass.frame.watches[tile.watch];
        const WatchStats& stats = pass.stats[tile.watch];
        const std::string type = watch.kind == WatchKind::None ? "" : "  " + typeName(watch);
        put(text, (watch.watch.trigger ? "if " : "") + tile.name);
        draw->AddText(ImVec2(x + ImGui::CalcTextSize(((watch.watch.trigger ? "if " : "") + tile.name).c_str()).x,
                             y - line), dim, type.c_str());
        if (watch.kind == WatchKind::None) {
            put(dim, "line " + std::to_string(watch.watch.line));
            put(dim, "no pixel ran this line");
        } else if (watch.watch.trigger) {
            put(dim, "line " + std::to_string(watch.watch.line));
            if (stats.fired) put(kFired, "fired on " + std::to_string(stats.fired) + " pixels");
            else put(dim, "did not fire");
        } else {
            put(dim, "min  " + join(stats.min, watch.components, "%.3g", stats.finite));
            put(dim, "max  " + join(stats.max, watch.components, "%.3g", stats.finite));
            if (stats.nanCount || stats.infCount)
                put(kBad, "NaN " + std::to_string(stats.nanCount) + "   Inf " + std::to_string(stats.infCount));
            else {
                float mean[4];
                for (int c = 0; c < 4; c++) mean[c] = (float)stats.mean[c];
                put(dim, "mean " + join(mean, watch.components, "%.3g", stats.finite));
            }
        }
    }
    ImGui::PopID();
}

// The watch a tile shows, or null for a colour output.
const Watch* Viewer::watchOf(const Tile& tile) const {
    const auto& watches = session_->passes[tile.pass].renderer->program().watches;
    return tile.watch >= 0 && (size_t)tile.watch < watches.size() ? &watches[tile.watch] : nullptr;
}

std::string stageHeading(const Watch& watch) {
    const std::string stage = watch.stage();
    return stage == "none" ? "reached by no shader" : stage + " shader";
}

void Viewer::tileList() {
    if (!session_) {
        ImGui::TextDisabled("nothing loaded");
        return;
    }
    // Two levels of groups, both of which fold: the render passes in the
    // order they run, and in each the picture it draws, then the watches of
    // each shader stage.
    size_t pass = SIZE_MAX;
    std::string stage;
    bool passOpen = true, stageOpen = true;
    for (size_t i = 0; i < tiles_.size(); i++) {
        if (tiles_[i].pass != pass) {
            pass = tiles_[i].pass;
            stage.clear();
            stageOpen = true;
            const Pass& project = *session_->passes[pass].pass;
            const std::string label = project.name + "   " + std::filesystem::path(project.shader).filename().string() +
                                      "###pass" + std::to_string(pass);
            passOpen = ImGui::CollapsingHeader(label.c_str(), ImGuiTreeNodeFlags_DefaultOpen);
        }
        if (!passOpen) continue;
        if (const Watch* watch = watchOf(tiles_[i]); watch && stage != watch->stage()) {
            stage = watch->stage();
            const std::string label = stageHeading(*watch) + "###stage" + std::to_string(pass) + stage;
            stageOpen = ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_DefaultOpen |
                                                             ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                                             ImGuiTreeNodeFlags_SpanAvailWidth);
        }
        if (stageOpen) tileRow(i);
    }
    addPassButton();
}

// Colour and watch values at one pixel of a pass, read back from the GPU. The
// last answer is kept, so asking again for the same pixel of the same frame
// costs nothing, and renderFrame() has a pixel that is being looked at copied
// along with each new frame. Only a pixel not asked for before takes a submit
// of its own.
const PixelProbe& Viewer::probeAt(size_t passIndex, int x, int y) {
    probeAsked_ = renderSerial_;
    if (probeSerial_ != renderSerial_ || probePass_ != passIndex || probeX_ != x || probeY_ != y) {
        probe_ = session_->passes[passIndex].renderer->probe((uint32_t)std::max(x, 0), (uint32_t)std::max(y, 0));
        probeSerial_ = renderSerial_;
        probePass_ = passIndex;
        probeX_ = x;
        probeY_ = y;
    }
    return probe_;
}

void Viewer::canvas(Tile& tile, ImVec2 size) {
    ImGuiIO& io = ImGui::GetIO();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("canvas", size,
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle |
                               ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered(), active = ImGui::IsItemActive();

    // The canvas is a view of the scene, not a picture to move around: a drag
    // with the left or right button turns the camera the picture was drawn
    // with, the middle button slides it, the wheel moves it closer or further,
    // and a click that was not a drag pins the pixel. A shape has a camera of
    // its own, so that looking around it does not change what the shader is
    // given.
    const bool shaped = session_->passes[tile.pass].shape >= 0;
    const int cameraPass = shaped ? (int)tile.pass : cameraPassFor(tile.pass);
    if (ImGui::IsItemActivated()) dragged_ = false;
    const bool turning = active && (ImGui::IsMouseDragging(ImGuiMouseButton_Left) ||
                                    ImGui::IsMouseDown(ImGuiMouseButton_Right));
    const bool sliding = active && ImGui::IsMouseDown(ImGuiMouseButton_Middle);
    if (active && (turning || sliding || ImGui::IsMouseDragging(ImGuiMouseButton_Middle))) dragged_ = true;
    const bool moved = io.MouseDelta.x != 0 || io.MouseDelta.y != 0;
    const bool wheel = hovered && io.MouseWheel != 0;
    if (cameraPass >= 0 && (((turning || sliding) && moved) || wheel)) {
        Pass& seen = session_->project.passes[cameraPass];
        Camera& camera = shaped ? seen.shapeCamera : seen.camera;
        if (turning && moved) {
            camera.yaw -= io.MouseDelta.x * 0.4f;
            camera.pitch = std::clamp(camera.pitch + io.MouseDelta.y * 0.4f, -89.0f, 89.0f);
        }
        if (sliding && moved) {
            // The target moves with the mouse, as far as a point at its
            // distance moves on screen.
            const float yaw = camera.yaw * 3.14159265f / 180, pitch = camera.pitch * 3.14159265f / 180;
            const float right[3] = {std::cos(yaw), 0, -std::sin(yaw)};
            const float up[3] = {-std::sin(pitch) * std::sin(yaw), std::cos(pitch), -std::sin(pitch) * std::cos(yaw)};
            const float perPoint =
                2 * camera.distance * std::tan(camera.fov * 3.14159265f / 360) / std::max(size.y, 1.0f);
            for (int k = 0; k < 3; k++)
                camera.target[k] += (-io.MouseDelta.x * right[k] + io.MouseDelta.y * up[k]) * perPoint;
        }
        if (wheel) camera.distance = std::clamp(camera.distance * std::pow(0.9f, io.MouseWheel), 0.01f, 1e6f);
        needRender_ = true;
        // Turning the pass's own camera takes the view of its shapes along.
        if (!shaped) {
            seen.shapeCamera = seen.camera;
            shareView(cameraPass);
        }
    }
    const float width = (float)tile.picture.image.width, height = (float)tile.picture.image.height;
    const ImVec2 middle(origin.x + size.x / 2, origin.y + size.y / 2);

    // The size a picture needs to cover the canvas exactly, in the pixels of
    // the screen. Remembered here, acted on by followCanvas().
    const ImVec2 dots = io.DisplayFramebufferScale;
    const uint32_t wantedWidth = (uint32_t)std::clamp(std::round(size.x * dots.x), 16.0f, 8192.0f);
    const uint32_t wantedHeight = (uint32_t)std::clamp(std::round(size.y * dots.y), 16.0f, 8192.0f);
    if (wantedWidth != canvasWidth_ || wantedHeight != canvasHeight_) {
        canvasWidth_ = wantedWidth, canvasHeight_ = wantedHeight;
        canvasSince_ = glfwGetTime();
    }
    // The picture fits the canvas: one drawn for it covers it, any other is
    // shown whole, in the middle.
    zoom_ = std::max(0.01f, std::min(size.x / width, size.y / height));
    const ImVec2 p0(std::round(middle.x - width * zoom_ / 2), std::round(middle.y - height * zoom_ / 2));
    const ImVec2 p1(p0.x + width * zoom_, p0.y + height * zoom_);

    hovering_ = false;
    if (hovered) {
        const int x = (int)std::floor((io.MousePos.x - p0.x) / zoom_);
        const int y = (int)std::floor((io.MousePos.y - p0.y) / zoom_);
        if (x >= 0 && y >= 0 && x < (int)width && y < (int)height) hovering_ = true, hoverX_ = x, hoverY_ = y;
    }
    // A click that was not a drag pins the pixel, or lets go of it.
    if (ImGui::IsItemDeactivated() && !dragged_ && io.MouseReleased[ImGuiMouseButton_Left]) {
        if (hovering_ && !(pinned_ && pinX_ == hoverX_ && pinY_ == hoverY_)) pinned_ = true, pinX_ = hoverX_, pinY_ = hoverY_;
        else pinned_ = false;
    }

    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec2 corner(origin.x + size.x, origin.y + size.y);
    draw->PushClipRect(origin, corner, true);
    draw->AddRectFilled(origin, corner, IM_COL32(14, 14, 16, 255));
    // Pixels a watch did not run on are transparent and show this instead.
    draw->AddRectFilled(p0, p1, IM_COL32(34, 34, 40, 255));
    const ImGuiPlatformIO& platform = ImGui::GetPlatformIO();
    const bool exact = zoom_ >= 1 && platform.DrawCallback_SetSamplerNearest && platform.DrawCallback_SetSamplerLinear;
    if (exact) draw->AddCallback(platform.DrawCallback_SetSamplerNearest, nullptr);
    draw->AddImage(tile.picture.ref(), p0, p1);
    if (exact) draw->AddCallback(platform.DrawCallback_SetSamplerLinear, nullptr);

    auto mark = [&](int x, int y, ImU32 color) {
        const float side = std::max(zoom_, 1.0f);
        ImVec2 a(p0.x + x * zoom_, p0.y + y * zoom_), b(a.x + side, a.y + side);
        const float grow = std::max(0.0f, (7 * scale_ - side) / 2); // keep it visible when pixels are tiny
        a.x -= grow, a.y -= grow, b.x += grow, b.y += grow;
        draw->AddRect(ImVec2(a.x - 1, a.y - 1), ImVec2(b.x + 1, b.y + 1), IM_COL32(0, 0, 0, 255));
        draw->AddRect(a, b, color);
    };
    if (pinned_ && pinX_ < (int)width && pinY_ < (int)height) mark(pinX_, pinY_, IM_COL32(255, 220, 60, 255));
    if (hovering_ && zoom_ >= 6) mark(hoverX_, hoverY_, IM_COL32(255, 255, 255, 255));
    draw->PopClipRect();

    if (hovering_ && !active && !ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
        const SessionPass& pass = session_->passes[tile.pass];
        std::string value;
        if (tile.watch >= 0 && (size_t)tile.watch < pass.frame.watches.size()) {
            const WatchResult& watch = pass.frame.watches[tile.watch];
            const PixelProbe& probe = probeAt(tile.pass, hoverX_, hoverY_);
            value = probe.covered[tile.watch] ? valueText(watch, &probe.values[(size_t)tile.watch * 4])
                                              : "did not run here";
        }
        if (value.empty()) ImGui::SetTooltip("%d, %d", hoverX_, hoverY_);
        else ImGui::SetTooltip("%d, %d\n%s", hoverX_, hoverY_, value.c_str());
    }
}

void Viewer::centre() {
    Tile* tile = session_ ? selected() : nullptr;
    const ImGuiStyle& style = ImGui::GetStyle();

    if (tile) {
        const SessionPass& pass = session_->passes[tile->pass];
        ImGui::AlignTextToFramePadding();
        std::string title = (session_->project.hasPassList ? pass.pass->name + " / " : "") + tile->name;
        ImGui::TextUnformatted(title.c_str());
        const std::string step = stepOf(*tile);
        if (!step.empty()) {
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Text, kStep);
            ImGui::TextUnformatted(step.c_str());
            ImGui::PopStyleColor();
        }
        ImGui::SameLine(0, 14 * scale_);
        if (ImGui::Checkbox("Fill", &fill_)) saveFill(fill_);
        ImGui::SetItemTooltip("Draw the picture as large as this area instead of at the project's \"size\".\n"
                              "Passes of another size than the last one keep theirs, and `gpuspy run`\n"
                              "always uses the project's.");
        ImGui::SameLine();
        bool wire = wireShown(tile->pass);
        if (ImGui::Checkbox("Wire", &wire)) {
            wire_ = wire ? 1 : 0;
            applyWireframe();
        }
        ImGui::SetItemTooltip("W\nDraw the edges of the triangles instead of filling them, in every pass\n"
                              "that draws a mesh. The project file can say \"wireframe\": true for a pass.");
        bool canBeShape = false;
        for (size_t watch : session_->shapesOf((size_t)tile->pass))
            canBeShape = canBeShape || (tile->watch >= 0 && watch == (size_t)tile->watch);
        if (canBeShape) {
            ImGui::SameLine();
            bool shape = wantsShape(*tile);
            if (ImGui::Checkbox("Shape", &shape)) {
                shapeChoice_[tile->key] = shape;
                for (auto& other : tiles_) other.stale = true;
                needRender_ = true;
            }
            ImGui::SetItemTooltip("On: the mesh drawn where this watch puts it, which is the shape the mesh has\n"
                                  "at that point of the shader, in the fragment shader's colours. A float4 is\n"
                                  "divided by its w. A drag looks around the shape without moving the\n"
                                  "camera the shader is given. WATCH_SHAPE in the shader turns it on from the start.\n"
                                  "Off: the values of the watch, on the mesh as the shader draws it.");
        }

        if (tile->watch >= 0 && (size_t)tile->watch < pass.frame.watches.size() &&
            pass.frame.watches[tile->watch].kind != WatchKind::None && !shapeOf(*tile)) {
            ImGui::SameLine(0, 18 * scale_);
            auto found = ranges_.find(tile->key);
            int mode = found == ranges_.end() ? 0 : (int)found->second.mode;
            ImGui::SetNextItemWidth(190 * scale_);
            if (ImGui::Combo("##range", &mode, "range: auto\0range: min to max\0range: fixed\0")) {
                if (mode == 0) {
                    ranges_.erase(tile->key);
                } else {
                    RangeChoice& choice = ranges_[tile->key];
                    choice.mode = (RangeMode)mode;
                    if (found == ranges_.end()) choice.fixed[0] = tile->range[0], choice.fixed[1] = tile->range[1];
                }
                tile->stale = true;
            }
            ImGui::SetItemTooltip("Which values are shown as black and as full brightness.\n"
                                  "auto: 0 to 1 when every value fits, otherwise as min to max\n"
                                  "min to max: the smallest and largest value of each frame\n"
                                  "fixed: the two numbers you set");
            ImGui::SameLine();
            if (mode == (int)RangeMode::Fixed) {
                RangeChoice& choice = ranges_[tile->key];
                const float speed = std::max(1e-5f, std::fabs(choice.fixed[1] - choice.fixed[0]) * 0.005f);
                ImGui::SetNextItemWidth(220 * scale_);
                if (ImGui::DragFloat2("##fixed", choice.fixed, speed, 0, 0, "%.5g")) tile->stale = true;
            } else {
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("%.5g to %.5g", tile->range[0], tile->range[1]);
            }
        }
    }

    ImVec2 available = ImGui::GetContentRegionAvail();
    float errorHeight = 0;
    if (!error_.empty()) errorHeight = tile ? std::floor(available.y * 0.38f) : available.y;
    if (tile) {
        ImVec2 size(std::max(available.x, 16.0f),
                    std::max(available.y - errorHeight - (errorHeight ? style.ItemSpacing.y : 0), 16.0f));
        canvas(*tile, size);
    } else {
        hovering_ = false;
    }

    if (!error_.empty()) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, IM_COL32(48, 22, 22, 255));
        ImGui::BeginChild("error", ImVec2(0, errorHeight), ImGuiChildFlags_Borders);
        ImGui::PushStyleColor(ImGuiCol_Text, kError);
        ImGui::TextUnformatted(session_ ? "This version does not load. The picture is the last version that worked."
                                        : "The project does not load. Fix the file and it will be tried again.");
        ImGui::PopStyleColor();
        ImGui::Spacing();
        ImGui::PushTextWrapPos(0);
        ImGui::TextUnformatted(error_.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndChild();
        ImGui::PopStyleColor();
    }
}

// The pass whose camera and model the given pass is drawn with: its own if
// one of its inputs is a camera value of its own, else that of the pass whose
// camera values it reads ("@scene.proj"), else that of the nearest earlier
// pass (a post-processing pass shows what an earlier camera saw). A pass that
// reads its own camera and another's, as one that looks up a shadow map
// does, is drawn with its own. -1 if none.
int Viewer::cameraPassFor(size_t passIndex) const {
    for (size_t i = passIndex + 1; i-- > 0;) {
        int other = -1;
        for (auto& source : session_->passes[i].sources)
            if (!source.builtin.empty() && usesCamera(source.builtin)) {
                const int from = (int)(source.from - session_->project.passes.data());
                if (from == (int)i) return from;
                if (other < 0) other = from;
            }
        if (other >= 0) return other;
    }
    return -1;
}

// Passes that take the project's camera or model, rather than setting their
// own, keep seeing the same: one moved in the window moves them all, so that
// a pass drawing normals for outlines stays in step with the colours.
void Viewer::shareView(int passIndex) {
    if (passIndex < 0) return;
    auto& passes = session_->project.passes;
    const Pass& moved = passes[passIndex];
    for (size_t i = 0; i < passes.size(); i++) {
        if ((int)i == passIndex) continue;
        Pass& other = passes[i];
        if (!moved.ownCamera && !other.ownCamera) {
            const bool follows = same(other.shapeCamera, other.camera);
            other.camera = moved.camera;
            if (follows) other.shapeCamera = other.camera;
        }
        if (!moved.ownModel && !other.ownModel) other.model = moved.model;
    }
}

bool Viewer::anyEdit() const {
    for (size_t i = 0; i < originals_.size(); i++) {
        const Pass& pass = session_->project.passes[i];
        if (!same(pass.camera, originals_[i].camera) || !same(pass.model, originals_[i].model)) return true;
        for (auto& source : session_->passes[i].sources) {
            auto was = originals_[i].constants.find(source.path);
            if (was != originals_[i].constants.end() && was->second != source.numbers) return true;
        }
    }
    return false;
}

void Viewer::resetEdits() {
    for (size_t i = 0; i < originals_.size(); i++) {
        session_->project.passes[i].camera = originals_[i].camera;
        session_->project.passes[i].model = originals_[i].model;
        for (auto& source : session_->passes[i].sources) {
            auto was = originals_[i].constants.find(source.path);
            if (was != originals_[i].constants.end()) source.numbers = was->second;
        }
    }
    needRender_ = true;
    status_ = "back to the values in the project file";
    statusIsError_ = false;
}

// Puts the edited values on the clipboard the way the project file writes
// them, for pasting into it. Only what differs from the file is included.
void Viewer::copyEdits() {
    std::string out;
    for (size_t i = 0; i < originals_.size(); i++) {
        const Pass& pass = session_->project.passes[i];
        std::string part;
        if (!same(pass.camera, originals_[i].camera)) {
            const Camera& c = pass.camera;
            part += "\"camera\": { \"target\": " + jsonNumbers({c.target[0], c.target[1], c.target[2]}) +
                    ", \"distance\": " + jsonNumber(c.distance) + ", \"yaw\": " + jsonNumber(c.yaw) +
                    ", \"pitch\": " + jsonNumber(c.pitch) + ", \"fov\": " + jsonNumber(c.fov) +
                    ", \"near\": " + jsonNumber(c.nearPlane) + ", \"far\": " + jsonNumber(c.farPlane) + " },\n";
        }
        if (!same(pass.model, originals_[i].model)) {
            const Model& m = pass.model;
            part += "\"model\": { \"position\": " + jsonNumbers({m.position[0], m.position[1], m.position[2]}) +
                    ", \"rotate\": " + jsonNumbers({m.rotate[0], m.rotate[1], m.rotate[2]}) +
                    ", \"rotateY\": " + jsonNumber(m.rotateY) + ", \"spinY\": " + jsonNumber(m.spinY) +
                    ", \"scale\": " + jsonNumber(m.scale) + (m.fit ? "" : ", \"fit\": false") + " },\n";
        }
        std::string inputs;
        for (auto& source : session_->passes[i].sources) {
            auto was = originals_[i].constants.find(source.path);
            if (was == originals_[i].constants.end() || was->second == source.numbers) continue;
            inputs += std::string(inputs.empty() ? "" : ",\n") + "  \"" + source.path + "\": " +
                      (source.colour ? "\"" + hexOf(source.numbers).text() + "\"" : jsonNumbers(source.numbers));
        }
        if (!inputs.empty()) part += "\"inputs\": {\n" + inputs + "\n},\n";
        if (part.empty()) continue;
        if (session_->project.hasPassList) out += "// pass \"" + pass.name + "\"\n";
        out += part;
    }
    // Each part ends in a comma so that parts can follow each other; the last
    // one is left without, which is right at the end of an object.
    if (out.size() >= 2 && out.compare(out.size() - 2, 2, ",\n") == 0) out.erase(out.size() - 2, 1);
    ImGui::SetClipboardText(out.c_str());
    status_ = "copied the edited values as JSON; paste them into the project file";
    statusIsError_ = false;
}

// The pass being looked at: its shader and mesh, camera, model and inputs.
// What an input gets is chosen from a list and written to the project file
// at once; numbers can be dragged (Ctrl+click to type) and are written when
// Save is pressed.
void Viewer::inputsPanel(size_t passIndex) {
    const ImU32 kEdited = IM_COL32(120, 200, 255, 255);
    bool changed = false;

    // One row: the name, coloured when the value differs from the file, then
    // the widget. A right click on the name puts the file's value back.
    auto label = [&](const char* name, bool edited) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        if (edited) ImGui::PushStyleColor(ImGuiCol_Text, kEdited);
        ImGui::TextUnformatted(name);
        if (edited) ImGui::PopStyleColor();
        const bool reset = edited && ImGui::IsItemClicked(ImGuiMouseButton_Right);
        if (edited) ImGui::SetItemTooltip("Edited here. Right-click to go back to the project file's value.");
        ImGui::TableNextColumn();
        ImGui::SetNextItemWidth(-FLT_MIN);
        return reset;
    };
    auto number = [&](const char* name, float& value, float original, float speed, float low, float high,
                      const char* format) {
        ImGui::PushID(name);
        if (label(name, value != original)) value = original, changed = true;
        changed |= ImGui::DragFloat("##v", &value, speed, low, high, format, ImGuiSliderFlags_AlwaysClamp);
        ImGui::PopID();
    };
    auto beginRows = [](const char* id) {
        if (!ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingStretchProp)) return false;
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 0.36f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 0.64f);
        return true;
    };

    passPanel(passIndex);

    if (anyEdit()) {
        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_Text, kEdited);
        ImGui::TextUnformatted("Edited here, not in the file:");
        ImGui::PopStyleColor();
        if (ImGui::SmallButton("Save")) saveEdits();
        ImGui::SetItemTooltip("Writes the edited values into the project file (Ctrl+Z undoes it).");
        ImGui::SameLine();
        if (ImGui::SmallButton("Reset all")) resetEdits();
        ImGui::SameLine();
        if (ImGui::SmallButton("Copy as JSON")) copyEdits();
        ImGui::SetItemTooltip("Copies the edited values in the project file's format, to paste\n"
                              "into it by hand.");
    }

    const int cameraPass = cameraPassFor(passIndex);
    if (cameraPass >= 0) {
        Pass& pass = session_->project.passes[cameraPass];
        const PassOriginal& original = originals_[cameraPass];
        const bool own = (size_t)cameraPass == passIndex;
        ImGui::PushID("camera");
        ImGui::SeparatorText(own ? "Camera" : ("Camera of " + pass.name).c_str());
        if (beginRows("rows")) {
            Camera& c = pass.camera;
            number("distance", c.distance, original.camera.distance, std::max(0.005f, c.distance * 0.01f), 0.01f,
                   1e6f, "%.3f");
            number("yaw", c.yaw, original.camera.yaw, 0.5f, -1e6f, 1e6f, "%.1f deg");
            number("pitch", c.pitch, original.camera.pitch, 0.5f, -89.0f, 89.0f, "%.1f deg");
            number("fov", c.fov, original.camera.fov, 0.25f, 1.0f, 170.0f, "%.1f deg");
            const bool moved = c.target[0] != original.camera.target[0] || c.target[1] != original.camera.target[1] ||
                               c.target[2] != original.camera.target[2];
            if (label("target", moved)) memcpy(c.target, original.camera.target, sizeof c.target), changed = true;
            changed |= ImGui::DragFloat3("##target", c.target, 0.01f, 0, 0, "%.3f");
            ImGui::EndTable();
        }
        if (session_->passes[passIndex].shape >= 0)
            ImGui::TextDisabled("A drag looks around the shape\nand leaves this camera where it is.");
        else
            ImGui::TextDisabled("Drag the picture to orbit, middle-drag\nto slide, wheel for distance.");
        ImGui::SeparatorText(own ? "Model" : ("Model of " + pass.name).c_str());
        if (beginRows("model")) {
            Model& m = pass.model;
            const Model& was = original.model;
            auto three = [&](const char* name, float* value, const float* file, float speed, const char* format) {
                ImGui::PushID(name);
                const bool edited = value[0] != file[0] || value[1] != file[1] || value[2] != file[2];
                if (label(name, edited)) memcpy(value, file, sizeof(float) * 3), changed = true;
                changed |= ImGui::DragFloat3("##v", value, speed, 0, 0, format);
                ImGui::PopID();
            };
            three("position", m.position, was.position, 0.01f, "%.3f");
            three("rotate", m.rotate, was.rotate, 0.5f, "%.1f");
            number("rotateY", m.rotateY, original.model.rotateY, 0.5f, -1e6f, 1e6f, "%.1f deg");
            number("spinY", m.spinY, original.model.spinY, 0.5f, -1e6f, 1e6f, "%.1f deg/s");
            number("scale", m.scale, original.model.scale, std::max(0.001f, m.scale * 0.01f), 0.0001f, 1e6f, "%.3f");
            ImGui::EndTable();
        }
        ImGui::PopID();
        if (changed) shareView(cameraPass);
    }

    inputRows(passIndex, changed);
    if (changed) needRender_ = true;
}

ProjectEditor& Viewer::editor() {
    if (!editor_) editor_ = std::make_unique<ProjectEditor>(options_.project);
    return *editor_;
}

// The project file as it is now, and the files of its folder, for the editor.
void Viewer::readDocument() {
    try {
        document_ = editor().read();
    } catch (const std::exception&) {
        document_.reset();
    }
    files_ = listProjectFiles(std::filesystem::absolute(options_.project).parent_path().string());
}

// Makes a change to the project file and says what it was; the file watcher
// then reloads the project as after any change to it.
bool Viewer::edit(const std::function<void()>& change) {
    try {
        change();
    } catch (const std::exception& e) {
        status_ = std::string("not changed: ") + e.what();
        statusIsError_ = true;
        return false;
    }
    status_ = std::filesystem::path(options_.project).filename().string() + ": " + editor().lastChange();
    statusIsError_ = false;
    readDocument();
    return true;
}

std::vector<PassSummary> Viewer::summaries() const {
    std::vector<PassSummary> out;
    for (auto& pass : session_->passes) out.push_back({pass.pass->name, pass.renderer->grid()});
    return out;
}

// The value the project file gives an input of a pass: null when none.
Json Viewer::inputValue(size_t passIndex, const std::string& input) const {
    if (!document_) return nullptr;
    try {
        JsonText::Path path = ProjectEditor::passPath(*document_, passIndex);
        path.push_back("inputs");
        path.push_back(input);
        return document_->has(path) ? document_->value(path) : Json();
    } catch (const std::exception&) {
        return nullptr;
    }
}

// A path as the project file writes it: relative to its folder, with '/'.
std::string Viewer::projectRelative(const std::string& path) const {
    std::error_code error;
    const auto relative = std::filesystem::relative(path, session_->project.directory, error);
    return error || relative.empty() ? path : relative.generic_string();
}

// Compiles a shader of the project's folder to see what inputs it has; null
// (with the reason in the status line) when it does not compile.
std::unique_ptr<ShaderProgram> Viewer::compileForEditor(const std::string& relative) {
    try {
        const std::string path = (std::filesystem::path(session_->project.directory) / relative).string();
        return std::make_unique<ShaderProgram>(host_.compiler.compile(path, {}));
    } catch (const std::exception&) {
        return nullptr;
    }
}

// Writes a new shader for a pass from one of the starters, named after the
// pass, and returns its name as the project file writes it.
std::string Viewer::writeStarter(const std::string& passName, const std::string& kind) {
    namespace fs = std::filesystem;
    const fs::path directory = session_->project.directory;
    std::string stem = passName;
    for (int n = 2; fs::exists(directory / (stem + ".slang")); n++) stem = passName + std::to_string(n);
    const fs::path file = directory / (stem + ".slang");
    std::ofstream out(file, std::ios::binary);
    out << starterShader(kind, stem);
    out.close();
    if (!out) throw std::runtime_error("cannot write " + file.string());
    return stem + ".slang";
}

// Name, shader and mesh of the pass being looked at, and its place in the list.
void Viewer::passPanel(size_t index) {
    const SessionPass& state = session_->passes[index];
    const Pass& pass = *state.pass;
    const bool list = session_->project.hasPassList;
    const size_t count = session_->passes.size();
    ImGui::PushID("pass");
    ImGui::SeparatorText(list ? ("Pass " + pass.name).c_str() : "Pass");
    if (ImGui::BeginTable("rows", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 0.36f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 0.64f);
        auto row = [&](const char* name) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(name);
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(-FLT_MIN);
        };
        if (list) {
            row("name");
            if (renaming_ != pass.name) {
                renaming_ = pass.name;
                snprintf(renameText_, sizeof renameText_, "%s", pass.name.c_str());
            }
            if (ImGui::InputText("##name", renameText_, sizeof renameText_,
                                 ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CharsNoBlank |
                                     ImGuiInputTextFlags_AutoSelectAll)) {
                const std::string name = renameText_;
                if (edit([&] { editor().renamePass(index, name); })) afterReload_ = name + "/color";
            }
            ImGui::SetItemTooltip("Enter renames the pass, and what reads it.");
        }

        row("shader");
        const std::string shader = projectRelative(pass.shader);
        if (ImGui::BeginCombo("##shader", shader.c_str(), ImGuiComboFlags_HeightLarge)) {
            for (auto& file : files_.shaders)
                if (ImGui::Selectable(file.c_str(), file == shader) && file != shader) {
                    std::unique_ptr<ShaderProgram> program = compileForEditor(file);
                    edit([&] { editor().setShader(index, file, program.get(), summaries()); });
                }
            ImGui::SeparatorText("A new shader");
            for (auto [kind, label] : {std::pair<const char*, const char*>{"mesh", "that draws the mesh"},
                                       {"image", "that reads an earlier pass"}}) {
                if (std::string(kind) == "image" && index == 0) continue;
                if (!ImGui::Selectable(label)) continue;
                edit([&, kind = std::string(kind)] {
                    const std::string file = writeStarter(pass.name, kind);
                    std::unique_ptr<ShaderProgram> program = compileForEditor(file);
                    editor().setShader(index, file, program.get(), summaries(),
                                       kind == "image" ? Json("fullscreen") : Json());
                });
                readDocument();
            }
            ImGui::EndCombo();
        }
        ImGui::SetItemTooltip("%s", pass.shader.c_str());

        if (!state.renderer->grid()) {
            row("mesh");
            const std::string mesh = pass.meshFile.empty() ? pass.mesh : projectRelative(pass.meshFile);
            if (ImGui::BeginCombo("##mesh", mesh.c_str(), ImGuiComboFlags_HeightLarge)) {
                for (const char* shape : {"sphere", "cube", "plane", "quad", "fullscreen"})
                    if (ImGui::Selectable(shape, mesh == shape) && mesh != shape)
                        edit([&] { editor().setPassValue(index, "mesh", shape); });
                if (!files_.meshes.empty()) ImGui::SeparatorText("Files in the project's folder");
                for (auto& file : files_.meshes)
                    if (ImGui::Selectable(file.c_str(), file == mesh) && file != mesh)
                        edit([&] { editor().setPassValue(index, "mesh", file); });
                const bool fullscreen = pass.objects.empty() && pass.meshFile.empty() && pass.shape.shape == "fullscreen";
                if (!fullscreen) {
                    ImGui::SeparatorText("Add an object");
                    ImGui::PushID("add");
                    for (const char* shape : {"sphere", "cube", "plane", "quad"})
                        if (ImGui::Selectable(shape)) addObject(index, shape);
                    for (auto& file : files_.meshes)
                        if (ImGui::Selectable(file.c_str())) addObject(index, file);
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            ImGui::SetItemTooltip("Choosing a mesh draws that instead. \"Add an object\" draws it as well,\n"
                                  "next to what is there, each placed on its own (see Objects below).");
        }
        ImGui::EndTable();
    }
    if (!state.renderer->grid()) objectRows(index);
    if (list) {
        ImGui::BeginDisabled(index == 0);
        if (ImGui::SmallButton("Move up")) edit([&] { editor().movePass(index, -1); });
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(index + 1 >= count);
        if (ImGui::SmallButton("Move down")) edit([&] { editor().movePass(index, 1); });
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(count < 2);
        if (ImGui::SmallButton("Remove")) edit([&] { editor().removePass(index); });
        ImGui::SetItemTooltip("Takes the pass out of the project file, and the inputs of other passes that\n"
                              "read it. Its shader file stays. Ctrl+Z puts it back.");
        ImGui::EndDisabled();
    }
    ImGui::PopID();
}

// Puts one more object into the pass's mesh, turning a single mesh into a
// list of objects with that one first. It goes where the camera looks, a
// little to the right, so that it is in sight.
// Where the pass takes the project's mesh, the project's changes, so that
// every pass drawing it (one drawing normals for outlines, say) gets it too.
void Viewer::addObject(size_t index, const std::string& mesh) {
    const Pass& pass = session_->project.passes[index];
    const int cameraPass = cameraPassFor(index);
    const Camera& camera = session_->project.passes[cameraPass >= 0 ? (size_t)cameraPass : index].camera;
    const float yaw = camera.yaw * 3.14159265f / 180, aside = camera.distance * 0.25f;
    auto round2 = [](float v) { return std::round((double)v * 100) / 100; };
    const Json place = Json::array({round2(camera.target[0] + std::cos(yaw) * aside), round2(camera.target[1]),
                                    round2(camera.target[2] - std::sin(yaw) * aside)});
    edit([&] {
        editor().change("add an object", [&](JsonText& text) {
            const JsonText::Path path = ProjectEditor::placedPath(text, index, "mesh");
            Json added = {{"mesh", mesh}, {"model", {{"position", place}, {"scale", 0.5}}}};
            if (text.has(path) && text.value(path).is_array()) {
                text.insert(path, text.size(path), added);
                return;
            }
            Json first = {{"mesh", text.has(path) ? text.value(path) : Json("sphere")}};
            // A file the pass kept at its own size stays so as an object.
            if (!pass.meshFile.empty() && !pass.model.fit) first["model"] = {{"fit", false}};
            text.set(path, Json::array({first, added}));
        });
    });
}

// The objects of the pass's mesh, when it is a list: where each is, how it is
// turned and how large, and a way to take it out. A change is written to the
// project file when the drag ends, and the mesh is made again from it.
void Viewer::objectRows(size_t index) {
    const Pass& pass = session_->project.passes[index];
    if (pass.objects.empty()) return;
    ImGui::PushID("objects");
    ImGui::SeparatorText("Objects");
    auto write = [&](size_t k, const Model& model) {
        const Model& was = pass.objects[k].model;
        auto round4 = [](float v) { return std::round((double)v * 1e4) / 1e4; };
        edit([&] {
            editor().change("place an object", [&](JsonText& text) {
                JsonText::Path at = ProjectEditor::placedPath(text, index, "mesh");
                at.push_back(k);
                at.push_back(std::string("model"));
                auto put = [&](const char* key, const Json& value) {
                    JsonText::Path path = at;
                    path.push_back(std::string(key));
                    text.set(path, value);
                };
                if (memcmp(model.position, was.position, sizeof model.position))
                    put("position", Json::array({round4(model.position[0]), round4(model.position[1]),
                                                 round4(model.position[2])}));
                if (model.rotateY != was.rotateY) put("rotateY", round4(model.rotateY));
                if (model.scale != was.scale) put("scale", round4(model.scale));
            });
        });
    };
    int removed = -1;
    for (size_t k = 0; k < pass.objects.size(); k++) {
        const Placed& object = pass.objects[k];
        ImGui::PushID((int)k);
        const std::string key = pass.name + "/" + std::to_string(k) + "/" + object.mesh;
        Model shown = draftKey_ == key ? draft_ : object.model;
        ImGui::AlignTextToFramePadding();
        ImGui::Text("%zu  %s", k, object.mesh.c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("Remove")) removed = (int)k;
        ImGui::SetItemTooltip("Takes the object out of the mesh. Ctrl+Z puts it back.");
        if (ImGui::BeginTable("rows", 2, ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 0.36f);
            ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 0.64f);
            bool done = false;
            auto field = [&](const char* name, const std::function<void()>& widget) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("%s", name);
                ImGui::TableNextColumn();
                ImGui::SetNextItemWidth(-FLT_MIN);
                widget();
                if (ImGui::IsItemActive()) draftKey_ = key, draft_ = shown;
                done = done || ImGui::IsItemDeactivatedAfterEdit();
            };
            field("position", [&] { ImGui::DragFloat3("##position", shown.position, 0.01f, 0, 0, "%.3f"); });
            field("rotateY", [&] { ImGui::DragFloat("##rotateY", &shown.rotateY, 0.5f, -1e6f, 1e6f, "%.1f deg"); });
            field("scale", [&] {
                ImGui::DragFloat("##scale", &shown.scale, std::max(0.001f, std::fabs(shown.scale) * 0.01f), 1e-4f, 1e6f, "%.3f");
            });
            ImGui::EndTable();
            if (done) write(k, shown);
        }
        ImGui::PopID();
    }
    if (removed >= 0) {
        edit([&] {
            editor().change("remove an object", [&](JsonText& text) {
                const JsonText::Path path = ProjectEditor::placedPath(text, index, "mesh");
                if (pass.objects.size() > 1) {
                    JsonText::Path item = path;
                    item.push_back((size_t)removed);
                    text.remove(item);
                    return;
                }
                // The last one goes back to being the pass's mesh.
                JsonText::Path mesh = path;
                mesh.push_back((size_t)0);
                mesh.push_back(std::string("mesh"));
                text.set(path, text.value(mesh));
            });
        });
    }
    ImGui::PushTextWrapPos(0);
    ImGui::TextDisabled("Drag a value; the mesh is made again when you let go. The shader tells the "
                        "objects apart by its \"object\" vertex input, 0 for the first.");
    ImGui::PopTextWrapPos();
    ImGui::PopID();
}

// Every input of the pass's shader: where it gets its value from, chosen from
// what fits it, and the value itself where it is a number or a colour.
void Viewer::inputRows(size_t passIndex, bool& changed) {
    SessionPass& state = session_->passes[passIndex];
    const PassOriginal& original = originals_[passIndex];
    const ImU32 kEdited = IM_COL32(120, 200, 255, 255);
    const std::vector<InputSlot> slots = inputSlots(state.renderer->program());
    const std::vector<PassSummary> passes = summaries();

    ImGui::SeparatorText("Inputs");
    bool guessable = false;
    for (auto& slot : slots)
        guessable = guessable || (inputValue(passIndex, slot.path).is_null() && !guessInput(slot, passes, passIndex).is_null());
    if (guessable) {
        if (ImGui::SmallButton("Fill in by name"))
            edit([&] { editor().fillInputs(passIndex, state.renderer->program(), passes); });
        ImGui::SetItemTooltip("Gives the inputs that are not set a value their name suggests:\n"
                              "@viewProj for viewProj, @time for time, the pass before for source.");
    }
    if (slots.empty()) ImGui::TextDisabled("none");

    for (auto& slot : slots) {
        ImGui::PushID(slot.path.c_str());
        UniformSource* source = nullptr;
        for (auto& s : state.sources)
            if (s.path == slot.path) source = &s;
        const UniformField* field = slot.kind == InputSlot::Numbers ? &slot.field : nullptr;
        const size_t n = source ? source->numbers.size() : 0;
        const bool editable = source && source->constant() && field && field->rows == 1 && field->count == 1 &&
                              n >= 1 && n <= 4;
        auto was = original.constants.find(slot.path);
        const bool edited = editable && was != original.constants.end() && was->second != source->numbers;

        // The name, and its type.
        if (edited) ImGui::PushStyleColor(ImGuiCol_Text, kEdited);
        ImGui::TextUnformatted(slot.path.c_str());
        if (edited) ImGui::PopStyleColor();
        if (edited && ImGui::IsItemClicked(ImGuiMouseButton_Right)) source->numbers = was->second, changed = true;
        if (edited) ImGui::SetItemTooltip("Edited here. Right-click to go back to the project file's value.");
        ImGui::SameLine();
        ImGui::TextDisabled("%s", slot.type.c_str());
        ImGui::Indent();

        // Where it comes from.
        if (slot.kind == InputSlot::Output) {
            ImGui::TextDisabled("the picture this pass writes");
        } else {
            const std::vector<InputChoice> choices = choicesFor(slot, passes, passIndex, files_);
            const Json current = inputValue(passIndex, slot.path);
            const int chosen = choiceOf(choices, current);
            std::string shown = chosen >= 0 ? choices[(size_t)chosen].label : current.dump();
            if (shown.size() > 60) shown = shown.substr(0, 57) + "...";
            bool type = false;
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (ImGui::BeginCombo("##from", shown.c_str(), ImGuiComboFlags_HeightLarge)) {
                std::string group;
                for (size_t i = 0; i < choices.size(); i++) {
                    const InputChoice& choice = choices[i];
                    if (choice.group != group) {
                        group = choice.group;
                        if (!group.empty()) ImGui::SeparatorText(group.c_str());
                    }
                    ImGui::PushID((int)i);
                    if (ImGui::Selectable(choice.label.c_str(), (int)i == chosen) && (int)i != chosen) {
                        const Json value = choice.value;
                        const std::string path = slot.path;
                        edit([&] {
                            if (value.is_null()) editor().clearInput(passIndex, path);
                            else editor().setInput(passIndex, path, value);
                        });
                    }
                    if (!choice.note.empty()) {
                        ImGui::SameLine();
                        ImGui::TextDisabled("%s", choice.note.c_str());
                    }
                    ImGui::PopID();
                }
                ImGui::SeparatorText("");
                type = ImGui::Selectable("type a value...");
                ImGui::EndCombo();
            }
            if (type) {
                typing_ = slot.path;
                snprintf(typed_, sizeof typed_, "%s", current.is_null() ? "" : current.dump().c_str());
                ImGui::OpenPopup("type");
            }
            if (ImGui::BeginPopup("type")) {
                ImGui::TextDisabled("A value as the project file writes it: 0.5, [1, 0, 0],\n"
                                    "\"=sin(time)\", \"#ff8800\", \"@time\" or a file name.");
                if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
                ImGui::SetNextItemWidth(360 * scale_);
                if (ImGui::InputText("##typed", typed_, sizeof typed_, ImGuiInputTextFlags_EnterReturnsTrue)) {
                    const std::string text = typed_;
                    Json value;
                    try {
                        value = Json::parse(text);
                    } catch (const std::exception&) {
                        value = text; // a name, written without its quotes
                    }
                    const std::string path = typing_;
                    edit([&] {
                        if (text.empty()) editor().clearInput(passIndex, path);
                        else editor().setInput(passIndex, path, value);
                    });
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }
        }

        // The value, where it can be changed here or is worth seeing.
        if (editable) {
            if (source->colour) {
                // Written as "#rrggbb" in the file and edited the same way: the
                // picker works in the colours of the screen, 8 bits a channel,
                // and the shader gets the linear values.
                const HexColour now = hexOf(source->numbers);
                float v[4] = {now.rgba[0] / 255.0f, now.rgba[1] / 255.0f, now.rgba[2] / 255.0f, now.rgba[3] / 255.0f};
                const ImGuiColorEditFlags flags = ImGuiColorEditFlags_DisplayHex | ImGuiColorEditFlags_Uint8 |
                                                  ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_AlphaBar;
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (n == 4 ? ImGui::ColorEdit4("##hex", v, flags) : ImGui::ColorEdit3("##hex", v, flags)) {
                    HexColour picked;
                    for (size_t k = 0; k < n; k++) picked.rgba[k] = (uint8_t)std::lround(std::clamp(v[k], 0.0f, 1.0f) * 255);
                    std::vector<double> linear = picked.linear();
                    linear.resize(n);
                    source->numbers = linear;
                    changed = true;
                }
            } else if (field->scalar == ScalarKind::Bool) {
                for (size_t k = 0; k < n; k++) {
                    bool on = source->numbers[k] != 0;
                    ImGui::PushID((int)k);
                    if (k) ImGui::SameLine();
                    if (ImGui::Checkbox("##b", &on)) source->numbers[k] = on ? 1 : 0, changed = true;
                    ImGui::PopID();
                }
            } else if (field->scalar == ScalarKind::Float) {
                float v[4] = {0, 0, 0, 0};
                for (size_t k = 0; k < n; k++) v[k] = (float)source->numbers[k];
                bool moved = false;
                if (n >= 3 && looksLikeColour(slot.path)) {
                    const ImGuiColorEditFlags flags = ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel |
                                                      ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR |
                                                      ImGuiColorEditFlags_AlphaBar;
                    moved |= n == 4 ? ImGui::ColorEdit4("##colour", v, flags) : ImGui::ColorEdit3("##colour", v, flags);
                    ImGui::SameLine();
                }
                float largest = 0;
                for (size_t k = 0; k < n; k++) largest = std::max(largest, std::fabs(v[k]));
                ImGui::SetNextItemWidth(-FLT_MIN);
                moved |= ImGui::DragScalarN("##v", ImGuiDataType_Float, v, (int)n, std::max(0.002f, largest * 0.005f),
                                            nullptr, nullptr, "%.4g");
                if (moved) {
                    for (size_t k = 0; k < n; k++) source->numbers[k] = v[k];
                    changed = true;
                }
            } else {
                int v[4] = {0, 0, 0, 0};
                for (size_t k = 0; k < n; k++) v[k] = (int)source->numbers[k];
                const int zero = 0;
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::DragScalarN("##v", ImGuiDataType_S32, v, (int)n, 0.1f,
                                       field->scalar == ScalarKind::Uint ? &zero : nullptr, nullptr, "%d")) {
                    for (size_t k = 0; k < n; k++) source->numbers[k] = v[k];
                    changed = true;
                }
            }
        } else if (source) {
            // Computed values and matrices are shown as they went to the shader.
            for (auto& formula : source->formulas)
                if (!formula.empty()) ImGui::TextDisabled("= %s", formula.text().c_str());
            auto sent = state.info.uniforms.find(source->path);
            if (sent != state.info.uniforms.end()) {
                const std::vector<double>& values = sent->second;
                const size_t perLine = values.size() == 16 ? 4 : values.size() == 9 ? 3 : values.size();
                for (size_t at = 0; at < values.size(); at += perLine) {
                    std::string line;
                    char text[32];
                    for (size_t k = at; k < std::min(values.size(), at + perLine); k++) {
                        snprintf(text, sizeof text, values.size() > 4 ? "%8.3f" : "%.5g", values[k]);
                        line += (k > at ? "  " : "") + std::string(text);
                    }
                    ImGui::TextDisabled("%s", line.c_str());
                }
            }
        }
        ImGui::Unindent();
        ImGui::PopID();
    }
}

// Writes the camera, model and numbers edited here into the project file.
void Viewer::saveEdits() {
    // What dragging leaves, such as 26.200005, written as 26.2: places and
    // angles to 4 decimals, the numbers of inputs to 6 digits.
    auto placed = [](float v) { return std::round((double)v * 1e4) / 1e4; };
    auto digits = [](double v) {
        char text[32];
        snprintf(text, sizeof text, "%.6g", v);
        return std::strtod(text, nullptr);
    };
    auto three = [&](const float* v) { return Json::array({placed(v[0]), placed(v[1]), placed(v[2])}); };
    edit([&] {
        editor().change("saved the values edited here", [&](JsonText& text) {
            for (size_t i = 0; i < originals_.size(); i++) {
                const Pass& pass = session_->project.passes[i];
                const Camera& c = pass.camera;
                const Camera& oc = originals_[i].camera;
                auto put = [&](const char* what, const char* key, const Json& value) {
                    JsonText::Path path = ProjectEditor::placedPath(text, i, what);
                    path.push_back(key);
                    text.set(path, value);
                };
                if (memcmp(c.target, oc.target, sizeof c.target)) put("camera", "target", three(c.target));
                if (c.distance != oc.distance) put("camera", "distance", placed(c.distance));
                if (c.yaw != oc.yaw) put("camera", "yaw", placed(c.yaw));
                if (c.pitch != oc.pitch) put("camera", "pitch", placed(c.pitch));
                if (c.fov != oc.fov) put("camera", "fov", placed(c.fov));
                const Model& m = pass.model;
                const Model& om = originals_[i].model;
                if (memcmp(m.position, om.position, sizeof m.position)) put("model", "position", three(m.position));
                if (memcmp(m.rotate, om.rotate, sizeof m.rotate)) put("model", "rotate", three(m.rotate));
                if (m.rotateY != om.rotateY) put("model", "rotateY", placed(m.rotateY));
                if (m.spinY != om.spinY) put("model", "spinY", placed(m.spinY));
                if (m.scale != om.scale) put("model", "scale", placed(m.scale));
                for (auto& source : session_->passes[i].sources) {
                    auto was = originals_[i].constants.find(source.path);
                    if (was == originals_[i].constants.end() || was->second == source.numbers) continue;
                    Json value;
                    if (source.colour) {
                        value = hexOf(source.numbers).text();
                    } else if (source.numbers.size() == 1) {
                        value = digits(source.numbers[0]);
                    } else {
                        value = Json::array();
                        for (double v : source.numbers) value.push_back(digits(v));
                    }
                    JsonText::Path path = ProjectEditor::passPath(text, i);
                    path.push_back("inputs");
                    path.push_back(source.path);
                    text.set(path, value);
                }
            }
        });
    });
}

void Viewer::undoEdit() {
    if (!editor_) return;
    try {
        if (editor_->undo()) {
            status_ = std::filesystem::path(options_.project).filename().string() + ": " + editor_->lastChange();
            statusIsError_ = false;
        } else {
            status_ = "nothing to undo: the project file was changed elsewhere since";
            statusIsError_ = true;
        }
    } catch (const std::exception& e) {
        status_ = std::string("cannot undo: ") + e.what();
        statusIsError_ = true;
    }
    readDocument();
}

// The button under the list of passes, and what it opens.
void Viewer::addPassButton() {
    ImGui::Spacing();
    if (ImGui::Button("Add a pass")) {
        const size_t count = session_->passes.size();
        std::string name;
        for (size_t n = count + 1; name.empty() || session_->project.findPass(name); n++) name = "pass" + std::to_string(n);
        snprintf(newName_, sizeof newName_, "%s", name.c_str());
        newKind_ = count > 0 ? 1 : 0;
        newShader_ = 0;
        newMesh_ = newKind_ == 1 ? "fullscreen" : "sphere";
        ImGui::OpenPopup("add pass");
    }
    ImGui::SetItemTooltip("Adds a pass after the last one, with a new shader or one of the folder.");
    if (!ImGui::BeginPopup("add pass")) return;
    ImGui::SeparatorText("A new pass, after the last one");
    ImGui::SetNextItemWidth(240 * scale_);
    ImGui::InputText("name", newName_, sizeof newName_, ImGuiInputTextFlags_CharsNoBlank);
    ImGui::Spacing();
    if (ImGui::RadioButton("a new shader that draws the mesh", newKind_ == 0)) newKind_ = 0, newMesh_ = "sphere";
    if (!session_->passes.empty() &&
        ImGui::RadioButton("a new shader that reads the pass before", newKind_ == 1))
        newKind_ = 1, newMesh_ = "fullscreen";
    if (!files_.shaders.empty() && ImGui::RadioButton("a shader of the folder", newKind_ == 2)) newKind_ = 2;
    if (newKind_ == 2) {
        newShader_ = std::clamp(newShader_, 0, (int)files_.shaders.size() - 1);
        ImGui::Indent();
        ImGui::SetNextItemWidth(240 * scale_);
        if (ImGui::BeginCombo("##shader", files_.shaders[(size_t)newShader_].c_str())) {
            for (size_t i = 0; i < files_.shaders.size(); i++)
                if (ImGui::Selectable(files_.shaders[i].c_str(), (int)i == newShader_)) newShader_ = (int)i;
            ImGui::EndCombo();
        }
        ImGui::Unindent();
    }
    ImGui::Spacing();
    ImGui::SetNextItemWidth(240 * scale_);
    if (ImGui::BeginCombo("mesh", newMesh_.c_str())) {
        for (const char* shape : {"sphere", "cube", "plane", "quad", "fullscreen"})
            if (ImGui::Selectable(shape, newMesh_ == shape)) newMesh_ = shape;
        for (auto& file : files_.meshes)
            if (ImGui::Selectable(file.c_str(), newMesh_ == file)) newMesh_ = file;
        ImGui::EndCombo();
    }
    ImGui::Spacing();
    if (ImGui::Button("Add")) {
        const std::string name = newName_;
        const bool added = edit([&] {
            if (session_->project.findPass(name)) throw std::runtime_error("there is already a pass called " + name);
            bool plain = !name.empty();
            for (char c : name) plain = plain && (std::isalnum((unsigned char)c) || c == '_' || c == '-');
            if (!plain) throw std::runtime_error("a pass's name may only have letters, digits, _ and -");
            const std::string shader = newKind_ == 2 ? files_.shaders[(size_t)newShader_]
                                                     : writeStarter(name, newKind_ == 1 ? "image" : "mesh");
            std::unique_ptr<ShaderProgram> program = compileForEditor(shader);
            std::vector<PassSummary> passes = summaries();
            passes.push_back({name, program && program->grid()});
            Json pass = {{"name", name}, {"shader", shader}};
            if (!program || !program->grid()) pass["mesh"] = newMesh_;
            if (program) {
                Json inputs = Json::object();
                for (auto& slot : inputSlots(*program)) {
                    const Json guess = guessInput(slot, passes, passes.size() - 1);
                    if (!guess.is_null()) inputs[slot.path] = guess;
                }
                if (!inputs.empty()) pass["inputs"] = inputs;
            }
            editor().addPass(pass);
        });
        if (added) {
            afterReload_ = name + "/color";
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

void Viewer::side() {
    Tile* tile = session_ ? selected() : nullptr;
    if (!tile) {
        ImGui::TextDisabled("nothing loaded");
        return;
    }
    const SessionPass& pass = session_->passes[tile->pass];
    const Frame& frame = pass.frame;
    if (pinned_ && (pinX_ >= (int)frame.width || pinY_ >= (int)frame.height)) pinned_ = false;

    ImGui::SeparatorText("Pixel");
    if (!pinned_ && !hovering_) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextDisabled("Move the mouse over the picture to read every watch at that pixel. Click to keep a "
                            "pixel while the frames play.");
        ImGui::PopTextWrapPos();
    } else if (frame.width) {
        // The pinned pixel is shown unless the mouse is over another one.
        const bool live = hovering_;
        const int x = live ? hoverX_ : pinX_, y = live ? hoverY_ : pinY_;
        const PixelProbe& probe = probeAt(tile->pass, x, y);
        ImGui::Text("x %d   y %d", x, y);
        if (pinned_) {
            ImGui::SameLine();
            ImGui::TextDisabled(live && (x != pinX_ || y != pinY_) ? "(pinned: %d, %d)" : "(pinned)", pinX_, pinY_);
            ImGui::SameLine();
            if (ImGui::SmallButton("unpin")) pinned_ = false;
        }
        // The names get the room the longest of them needs, within reason.
        float widest = 0;
        for (auto& listed : tiles_) {
            if (listed.pass != tile->pass || listed.watch < 0 || (size_t)listed.watch >= frame.watches.size()) continue;
            const Watch& watch = frame.watches[(size_t)listed.watch].watch;
            widest = std::max(widest, ImGui::CalcTextSize(((watch.trigger ? "if " : "") + watch.name).c_str()).x);
        }
        const float room = ImGui::GetContentRegionAvail().x;
        const float names = std::min(std::max(widest + ImGui::GetStyle().CellPadding.x * 2, room * 0.25f), room * 0.6f);
        if (ImGui::BeginTable("values", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthFixed, names);
            ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted("color");
            ImGui::TableNextColumn();
            if (probe.floatColor) {
                ImGui::TextUnformatted(join(probe.colorFloat, 4, "%.4g").c_str());
            } else {
                const uint8_t* c = probe.color;
                ImGui::Text("%u  %u  %u  %u", c[0], c[1], c[2], c[3]);
            }
            // In the order of the tiles: stage by stage.
            std::string stage;
            for (auto& listed : tiles_) {
                if (listed.pass != tile->pass || listed.watch < 0 || (size_t)listed.watch >= frame.watches.size())
                    continue;
                const size_t w = (size_t)listed.watch;
                const WatchResult& watch = frame.watches[w];
                if (stage != watch.watch.stage()) {
                    stage = watch.watch.stage();
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    // A heading takes the whole row, not just its column.
                    const ImVec2 at = ImGui::GetCursorScreenPos();
                    ImGui::PushClipRect(at, ImVec2(at.x + room, at.y + ImGui::GetTextLineHeightWithSpacing()), false);
                    ImGui::TextDisabled("%s", stageHeading(watch.watch).c_str());
                    ImGui::PopClipRect();
                }
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(((watch.watch.trigger ? "if " : "") + watch.watch.name).c_str());
                ImGui::TableNextColumn();
                if (watch.kind == WatchKind::None || !probe.covered[w]) {
                    ImGui::TextDisabled("did not run here");
                    continue;
                }
                const float* v = &probe.values[w * 4];
                bool bad = false;
                for (uint32_t c = 0; c < watch.components; c++) bad = bad || !std::isfinite(v[c]);
                const bool fired = watch.watch.trigger && v[0] != 0;
                if (bad || fired) ImGui::PushStyleColor(ImGuiCol_Text, bad ? kBad : kFired);
                // All of a vector is shown: with fewer digits if that makes it
                // fit, on a second line if not.
                const float fits = ImGui::GetContentRegionAvail().x;
                std::string text = valueText(watch, v);
                for (int digits = 5; digits >= 4 && ImGui::CalcTextSize(text.c_str()).x > fits; digits--)
                    text = valueText(watch, v, digits);
                ImGui::PushTextWrapPos(0);
                ImGui::TextUnformatted(text.c_str());
                ImGui::PopTextWrapPos();
                if (bad || fired) ImGui::PopStyleColor();
            }
            ImGui::EndTable();
        }
    }

    if (!triggers_.empty()) {
        ImGui::SeparatorText("CAPTURE_IF fired on");
        for (size_t i = 0; i < triggers_.size(); i++) {
            // Runs of frames next to each other take one line.
            size_t last = i;
            while (last + 1 < triggers_.size() && triggers_[last + 1].first == triggers_[last].first + 1 &&
                   triggers_[last + 1].second == triggers_[i].second)
                last++;
            char label[96];
            if (last > i) snprintf(label, sizeof label, "frames %u to %u", triggers_[i].first, triggers_[last].first);
            else snprintf(label, sizeof label, "frame %u", triggers_[i].first);
            ImGui::PushID((int)i);
            if (ImGui::SmallButton(label)) {
                frame_ = triggers_[i].first;
                playing_ = false;
                needRender_ = true;
            }
            ImGui::PopID();
            ImGui::SameLine();
            ImGui::TextDisabled("%s", triggers_[i].second.c_str());
            i = last;
        }
    }

    inputsPanel(tile->pass);

    ImGui::SeparatorText("Loaded");
    ImGui::PushTextWrapPos(0);
    for (auto& line : messages_) ImGui::TextDisabled("%s", line.c_str());
    if (timingStarted_)
        for (auto& line : session_->describeTiming(timing_)) ImGui::TextDisabled("%s", line.c_str());
    ImGui::TextDisabled("watching %zu files for changes", watcher_.size());
    ImGui::PopTextWrapPos();
}

// Zen: the selected picture over the whole window, nothing else. Z or Esc
// brings the rest back; the keys and the mouse do what they do otherwise.
void Viewer::zen() {
    Tile* tile = session_ ? selected() : nullptr;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size = ImGui::GetContentRegionAvail();
    if (tile) canvas(*tile, ImVec2(std::max(size.x, 16.0f), std::max(size.y, 16.0f)));
    else hovering_ = false;
    ImDrawList* draw = ImGui::GetForegroundDrawList();
    const float pad = 10 * scale_;
    float y = origin.y + pad;
    auto say = [&](const std::string& text, ImU32 colour) {
        const ImVec2 at(origin.x + pad, y), extent = ImGui::CalcTextSize(text.c_str());
        draw->AddRectFilled(ImVec2(at.x - 6 * scale_, at.y - 3 * scale_),
                            ImVec2(at.x + extent.x + 6 * scale_, at.y + extent.y + 3 * scale_), IM_COL32(0, 0, 0, 170),
                            4 * scale_);
        draw->AddText(at, colour, text.c_str());
        y += extent.y + 10 * scale_;
    };
    if (!error_.empty()) say(session_ ? "This version does not load: Z to see why" : "The project does not load: Z to see why",
                             IM_COL32(255, 120, 110, 255));
    // A reminder of the way back, for a moment.
    const double shown = glfwGetTime() - zenSince_;
    if (shown < 3) {
        const float alpha = (float)std::clamp(3 - shown, 0.0, 1.0);
        say("Z or Esc: back to the panels", IM_COL32(230, 230, 230, (int)(alpha * 255)));
    }
}

void Viewer::ui() {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    const bool bare = zen_;
    if (bare) ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin("gpuspy", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollWithMouse);
    if (bare) ImGui::PopStyleVar();
    keys();
    if (zen_) {
        zen();
        ImGui::End();
        return;
    }
    toolbar();
    ImGui::Spacing();

    const ImGuiStyle& style = ImGui::GetStyle();
    const float total = ImGui::GetContentRegionAvail().x;
    const float sideWidth = std::min(360 * scale_, total * 0.28f);
    ImGui::BeginChild("tiles", ImVec2(std::min(330 * scale_, total * 0.28f), 0),
                      ImGuiChildFlags_Borders | ImGuiChildFlags_ResizeX);
    tileList();
    ImGui::EndChild();
    ImGui::SameLine();
    const float centreWidth = std::max(ImGui::GetContentRegionAvail().x - sideWidth - style.ItemSpacing.x, 64.0f);
    ImGui::BeginChild("centre", ImVec2(centreWidth, 0), 0,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    centre();
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginChild("side", ImVec2(0, 0), ImGuiChildFlags_Borders);
    side();
    ImGui::EndChild();
    ImGui::End();
}

void Viewer::drawFrame(ImDrawData* data) {
    VkDevice device = gpu_->device;
    check(vkWaitForFences(device, 1, &frameDone_, VK_TRUE, UINT64_MAX), "waiting for the last frame");
    uint32_t index = 0;
    VkResult result = vkAcquireNextImageKHR(device, swapchain_->handle, UINT64_MAX, acquired_, VK_NULL_HANDLE, &index);
    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        rebuildSwapchain_ = true;
        return;
    }
    if (result == VK_SUBOPTIMAL_KHR) rebuildSwapchain_ = true;
    else check(result, "getting a window image");
    check(vkResetFences(device, 1, &frameDone_), "resetting a fence");

    check(vkResetCommandBuffer(commands_, 0), "resetting a command buffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(commands_, &begin), "beginning a command buffer");
    // The pictures that are due, before the interface that shows them.
    std::vector<Inspector::Preview> jobs;
    for (auto& tile : tiles_) {
        if (!tile.due || jobs.size() == Inspector::kMaxPreviews) continue; // the rest next time
        tile.due = false;
        jobs.push_back(tile.job);
    }
    if (!jobs.empty()) host_.inspect().preview(commands_, jobs);

    Image target;
    target.image = swapchain_->images[index];
    transition(commands_, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = swapchain_->views[index];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{0.06f, 0.06f, 0.07f, 1.0f}};
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, swapchain_->extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
    vkCmdBeginRendering(commands_, &rendering);
    ImGui_ImplVulkan_RenderDrawData(data, commands_);
    vkCmdEndRendering(commands_);
    transition(commands_, target, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    check(vkEndCommandBuffer(commands_), "ending a command buffer");

    // The whole command buffer waits for the image, layout change included.
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &acquired_;
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands_;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &swapchain_->rendered[index];
    check(vkQueueSubmit(gpu_->queue, 1, &submit, frameDone_), "submitting a frame");

    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &swapchain_->rendered[index];
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_->handle;
    present.pImageIndices = &index;
    result = vkQueuePresentKHR(gpu_->queue, &present);
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) rebuildSwapchain_ = true;
    else check(result, "showing a frame");
}

int Viewer::run() {
    std::signal(SIGINT, [](int) { stopRequested = 1; });
    std::signal(SIGTERM, [](int) { stopRequested = 1; });
    setvbuf(stdout, nullptr, _IOLBF, 0);

    reload({});
    nextFrameAt_ = glfwGetTime();
    const uint32_t errorsAtStart = gpu_->validationErrors;

    while (!glfwWindowShouldClose(window_) && !stopRequested) {
        // Nothing moves while paused, so sleep until something happens.
        if (playing_ && session_) glfwPollEvents();
        else glfwWaitEventsTimeout(0.05);
        const double now = glfwGetTime();
        pollFiles(now);
        followCanvas(now);

        if (session_) {
            if (playing_ && now >= nextFrameAt_) {
                // Every frame is shown; a slow shader plays slower rather than skipping.
                const uint32_t frames = session_->project.frames;
                frame_ = frames > 1 ? (frame_ + 1) % frames : frame_ + 1;
                nextFrameAt_ = std::max(nextFrameAt_ + 1.0 / session_->project.fps, now - 0.1);
                needRender_ = true;
            }
            followShapes();
            if (needRender_) renderFrame();
            refreshPictures(now);
        }

        int width = 0, height = 0;
        glfwGetFramebufferSize(window_, &width, &height);
        if (width == 0 || height == 0) {
            glfwWaitEventsTimeout(0.1); // minimised
            continue;
        }
        if (rebuildSwapchain_ || (uint32_t)width != swapchain_->extent.width ||
            (uint32_t)height != swapchain_->extent.height || !swapchain_->handle) {
            rebuildSwapchain_ = false;
            if (!swapchain_->resize((uint32_t)width, (uint32_t)height)) continue;
        }

        updateScale();
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        ui();
        ImGui::Render();
        drawFrame(ImGui::GetDrawData());
    }
    printf("\n");
    return gpu_->validationErrors > errorsAtStart ? 2 : 0;
}

} // namespace

int view(Host& host, const ViewOptions& options) {
    Viewer viewer(host, options);
    return viewer.run();
}

} // namespace gpuspy
