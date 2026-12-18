// Headless Vulkan device plus the few resource helpers the renderer needs.
#pragma once
#include <volk/volk.h>

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpuspy {

struct GpuError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check(VkResult result, const char* what);

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr; // set for host-visible buffers
    VkDeviceSize size = 0;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0, layers = 1;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
};

struct GpuOptions {
    bool validation = false;  // enable the Khronos validation layer
    std::string deviceFilter; // pick the device whose name contains this text

    // For drawing into a window. `canPresent` tells whether a queue family of
    // a device can present to it; setting it restricts the choice of device
    // to those that can and enables VK_KHR_swapchain.
    std::vector<std::string> instanceExtensions;
    std::function<bool(VkInstance, VkPhysicalDevice, uint32_t queueFamily)> canPresent;
};

// Loads the Vulkan library, once: the system's, or on macOS the MoltenVK that
// a release has in lib/ next to the program when the system has none.
VkResult loadVulkan();

class Gpu {
public:
    explicit Gpu(const GpuOptions& options = {});
    ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    std::string deviceName;
    bool softwareDevice = false;
    uint32_t timestampBits = 0; // of the queue's timestamps; 0 when it has none
    bool storageWithoutFormat = false; // shaders may use an RWTexture2D that names no format
    bool wireframe = false;            // triangles can be drawn as their edges
    bool tessellation = false;         // hull and domain shaders
    bool geometry = false;             // geometry shaders
    bool accelerationStructures = false; // meshes can be built into something rays can hit
    bool rayQuery = false;             // rays traced inside a shader
    bool rayTracing = false;           // rays traced by shaders of their own: ray generation, hit, miss
    bool positionFetch = false;        // a ray can ask for the corners of the triangle it hit
    // Of the table that says which shader runs for what a ray does, and how
    // deep a ray traced from a ray's shader can go.
    uint32_t rayHandleSize = 0, rayHandleAlignment = 1, rayTableAlignment = 1, maxRayDepth = 0;
    bool meshShader = false;           // mesh shaders in place of the vertex shader
    bool taskShader = false;           // and task shaders in front of them
    uint32_t maxMeshVertices = 0, maxMeshPrimitives = 0; // the most one run of a mesh shader hands on
    uint32_t maxMeshGroups = 0;                           // the most groups one draw starts
    bool validationEnabled = false;
    uint32_t validationErrors = 0; // messages of severity "error" seen so far

    // Host-visible buffers stay mapped for their whole life.
    // `readBack` is for buffers the CPU reads: it asks for cached memory.
    // Host-visible memory without that flag is write-combined on some drivers
    // (NVIDIA), where reading it back takes tens of milliseconds per megabyte.
    Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool readBack = false);
    // A buffer only the GPU touches; it is not mapped.
    Buffer createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage);
    // Where a buffer made with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT is.
    VkDeviceAddress address(const Buffer& buffer);
    // `arrayView` makes the view a 2D array even when there is one layer.
    Image createImage(uint32_t width, uint32_t height, uint32_t layers, VkFormat format,
                      VkImageUsageFlags usage, VkImageAspectFlags aspect, bool arrayView);
    void destroy(Buffer& buffer);
    void destroy(Image& image);

    // Records commands with `record`, submits them and waits for completion.
    template <typename F> void submit(F&& record) {
        VkCommandBuffer cmd = beginCommands();
        record(cmd);
        endCommands(cmd);
    }

private:
    VkCommandBuffer beginCommands();
    void endCommands(VkCommandBuffer cmd);
    uint32_t memoryType(uint32_t typeBits, VkMemoryPropertyFlags flags);
    void allocate(Buffer& buffer, VkBufferUsageFlags usage, uint32_t memoryType, VkDeviceSize size);

    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
};

// Measures how long stretches of one command buffer take on the GPU. begin()
// goes first in the command buffer, a mark() after each stretch; once the
// commands have run, read() gives the milliseconds from each mark to the next.
// It gives nothing on a device whose queue has no timestamps.
class GpuTimer {
public:
    GpuTimer(Gpu& gpu, uint32_t maxMarks);
    ~GpuTimer();
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void begin(VkCommandBuffer cmd);
    void mark(VkCommandBuffer cmd);
    std::vector<double> read();

private:
    Gpu& gpu_;
    VkQueryPool pool_ = VK_NULL_HANDLE;
    uint32_t capacity_ = 0, used_ = 0;
};

// Changes an image's layout. Uses conservative stage and access masks.
void transition(VkCommandBuffer cmd, const Image& image, VkImageLayout from, VkImageLayout to);

} // namespace gpuspy
