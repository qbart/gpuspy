#include "gpu.h"

#include "platform.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

#ifdef __APPLE__
#include <dlfcn.h>
#endif

namespace gpuspy {

void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS)
        throw GpuError(std::string(what) + " failed (VkResult " + std::to_string((int)result) + ")");
}

// A device that has this extension requires it to be enabled. Its name is
// only in the beta headers.
static const char* const kPortabilitySubset = "VK_KHR_portability_subset";

static VKAPI_ATTR VkBool32 VKAPI_CALL onDebugMessage(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
    Gpu* gpu = (Gpu*)user;
    bool error = severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    if (error) gpu->validationErrors++;
    fprintf(stderr, "[vulkan %s] %s\n", error ? "error" : "warning", data->pMessage);
    return VK_FALSE;
}

VkResult loadVulkan() {
    static bool loaded = false;
    if (loaded) return VK_SUCCESS;
    VkResult result = volkInitialize();
#ifdef __APPLE__
    // A release brings MoltenVK along for a Mac that has no Vulkan installed.
    if (result != VK_SUCCESS) {
        const std::string bundled = (programDirectory() / "lib" / "libMoltenVK.dylib").string();
        if (void* module = dlopen(bundled.c_str(), RTLD_NOW | RTLD_LOCAL)) {
            if (void* entry = dlsym(module, "vkGetInstanceProcAddr")) {
                volkInitializeCustom((PFN_vkGetInstanceProcAddr)entry);
                result = VK_SUCCESS;
            }
        }
    }
#endif
    loaded = result == VK_SUCCESS;
    return result;
}

Gpu::Gpu(const GpuOptions& options) {
    check(loadVulkan(), "loading the Vulkan library");

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "gpuspy";
    app.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> layers, extensions;
    VkDebugUtilsMessengerCreateInfoEXT debug{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
    debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
    debug.pfnUserCallback = onDebugMessage;
    debug.pUserData = this;

    if (options.validation) {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> available(count);
        vkEnumerateInstanceLayerProperties(&count, available.data());
        for (auto& layer : available)
            if (!strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation")) validationEnabled = true;
        if (!validationEnabled)
            throw GpuError("validation was requested but VK_LAYER_KHRONOS_validation is not installed");
        layers.push_back("VK_LAYER_KHRONOS_validation");
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    for (auto& name : options.instanceExtensions) extensions.push_back(name.c_str());

    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    // Drivers that are not fully conformant, MoltenVK on macOS above all, are
    // only listed to programs that ask for them this way.
    {
        uint32_t count = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> available(count);
        vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data());
        for (uint32_t i = 0; i < count; i++)
            if (!strcmp(available[i].extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
                extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
                instanceInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
                break;
            }
    }
    instanceInfo.pApplicationInfo = &app;
    instanceInfo.enabledLayerCount = (uint32_t)layers.size();
    instanceInfo.ppEnabledLayerNames = layers.data();
    instanceInfo.enabledExtensionCount = (uint32_t)extensions.size();
    instanceInfo.ppEnabledExtensionNames = extensions.data();
    if (validationEnabled) instanceInfo.pNext = &debug;
    check(vkCreateInstance(&instanceInfo, nullptr, &instance), "creating the Vulkan instance");
    volkLoadInstance(instance);
    if (validationEnabled)
        check(vkCreateDebugUtilsMessengerEXT(instance, &debug, nullptr, &messenger_),
              "creating the debug messenger");

    // Pick the best device that has what we need: Vulkan 1.3 and storage image
    // writes from fragment shaders (used by the watch images).
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());

    int bestScore = -1;
    bool portabilitySubset = false; // the chosen device has the extension, which then has to be enabled
    for (VkPhysicalDevice candidate : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;
        if (!options.deviceFilter.empty() &&
            std::string(props.deviceName).find(options.deviceFilter) == std::string::npos)
            continue;

        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f13;
        vkGetPhysicalDeviceFeatures2(candidate, &f2);
        if (!f13.dynamicRendering || !f13.synchronization2 || !f2.features.fragmentStoresAndAtomics)
            continue;

        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, families.data());
        int family = -1;
        uint32_t familyTimestampBits = 0;
        for (uint32_t i = 0; i < familyCount; i++) {
            if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            if (options.canPresent && !options.canPresent(instance, candidate, i)) continue;
            family = (int)i;
            familyTimestampBits = families[i].timestampValidBits;
            break;
        }
        if (family < 0) continue;

        uint32_t extensionCount = 0;
        vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extensionCount, nullptr);
        std::vector<VkExtensionProperties> available(extensionCount);
        vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extensionCount, available.data());
        bool swapchain = false, subset = false;
        for (auto& extension : available) {
            swapchain = swapchain || !strcmp(extension.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
            subset = subset || !strcmp(extension.extensionName, kPortabilitySubset);
        }
        if (options.canPresent && !swapchain) continue;

        int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 4
                    : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3
                    : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU    ? 2
                                                                                 : 1;
        if (score > bestScore) {
            bestScore = score;
            physical = candidate;
            queueFamily = (uint32_t)family;
            properties = props;
            portabilitySubset = subset;
            timestampBits = props.limits.timestampPeriod > 0 ? familyTimestampBits : 0;
        }
    }
    if (bestScore < 0)
        throw GpuError(!options.deviceFilter.empty()
                           ? "no suitable Vulkan device matches '" + options.deviceFilter + "'"
                       : options.canPresent
                           ? "no Vulkan 1.3 device with fragment-shader storage writes can draw to the window"
                           : "no Vulkan 1.3 device with fragment-shader storage writes was found");
    deviceName = properties.deviceName;
    softwareDevice = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    // Slang's SV_VertexID and SV_InstanceID need draw parameters; turned on
    // where the device has them, which is nearly everywhere.
    VkPhysicalDeviceVulkan11Features has11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 has{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    has.pNext = &has11;
    vkGetPhysicalDeviceFeatures2(physical, &has);
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.shaderDrawParameters = has11.shaderDrawParameters;
    f13.pNext = &f11;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.features.fragmentStoresAndAtomics = VK_TRUE;
    // An RWTexture2D that names no format, which is how a compute shader
    // usually declares the image it writes to. Slang asks for both.
    storageWithoutFormat = has.features.shaderStorageImageWriteWithoutFormat &&
                           has.features.shaderStorageImageReadWithoutFormat;
    f2.features.shaderStorageImageWriteWithoutFormat = storageWithoutFormat;
    f2.features.shaderStorageImageReadWithoutFormat = storageWithoutFormat;
    wireframe = has.features.fillModeNonSolid;
    tessellation = has.features.tessellationShader;
    geometry = has.features.geometryShader;
    f2.features.fillModeNonSolid = wireframe;
    f2.features.tessellationShader = tessellation;
    f2.features.geometryShader = geometry;
    f2.pNext = &f13;

    // Ray queries: acceleration structures, which are built from buffers
    // given by their addresses, and the rays a shader traces through them.
    uint32_t extensionCount = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> deviceHas(extensionCount);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, deviceHas.data());
    auto hasExtension = [&](const char* name) {
        for (auto& extension : deviceHas)
            if (!strcmp(extension.extensionName, name)) return true;
        return false;
    };
    VkPhysicalDeviceVulkan12Features has12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR hasStructures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR hasQueries{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR hasFetch{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR hasPipelines{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    // Rays need something to hit, and then one of two ways to be traced:
    // inside any shader (a ray query), or by shaders of their own.
    const bool structureExtensions = hasExtension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                                     hasExtension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    const bool queryExtension = hasExtension(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    const bool pipelineExtension = hasExtension(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    const bool fetchExtension = hasExtension(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
    if (structureExtensions) {
        VkPhysicalDeviceFeatures2 ask{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        ask.pNext = &has12;
        has12.pNext = &hasStructures;
        void** next = &hasStructures.pNext;
        if (queryExtension) *next = &hasQueries, next = &hasQueries.pNext;
        if (pipelineExtension) *next = &hasPipelines, next = &hasPipelines.pNext;
        if (fetchExtension) *next = &hasFetch;
        vkGetPhysicalDeviceFeatures2(physical, &ask);
    }
    accelerationStructures = structureExtensions && has12.bufferDeviceAddress && hasStructures.accelerationStructure;
    rayQuery = accelerationStructures && queryExtension && hasQueries.rayQuery;
    rayTracing = accelerationStructures && pipelineExtension && hasPipelines.rayTracingPipeline;
    positionFetch = accelerationStructures && fetchExtension && hasFetch.rayTracingPositionFetch;
    if (rayTracing) {
        VkPhysicalDeviceRayTracingPipelinePropertiesKHR limits{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties2.pNext = &limits;
        vkGetPhysicalDeviceProperties2(physical, &properties2);
        rayHandleSize = limits.shaderGroupHandleSize;
        rayHandleAlignment = std::max(limits.shaderGroupHandleAlignment, 1u);
        rayTableAlignment = std::max(limits.shaderGroupBaseAlignment, 1u);
        maxRayDepth = limits.maxRayRecursionDepth;
    }
    // Mesh and task shaders.
    VkPhysicalDeviceMeshShaderFeaturesEXT meshFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    if (hasExtension(VK_EXT_MESH_SHADER_EXTENSION_NAME)) {
        VkPhysicalDeviceMeshShaderFeaturesEXT hasMesh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 ask{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        ask.pNext = &hasMesh;
        vkGetPhysicalDeviceFeatures2(physical, &ask);
        meshShader = hasMesh.meshShader;
        taskShader = meshShader && hasMesh.taskShader;
        VkPhysicalDeviceMeshShaderPropertiesEXT meshLimits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties2.pNext = &meshLimits;
        vkGetPhysicalDeviceProperties2(physical, &properties2);
        maxMeshVertices = meshLimits.maxMeshOutputVertices;
        maxMeshPrimitives = meshLimits.maxMeshOutputPrimitives;
        maxMeshGroups = taskShader ? std::min(meshLimits.maxTaskWorkGroupCount[0], meshLimits.maxMeshWorkGroupCount[0])
                                   : meshLimits.maxMeshWorkGroupCount[0];
    }
    if (meshShader) {
        meshFeatures.meshShader = VK_TRUE;
        meshFeatures.taskShader = taskShader;
        meshFeatures.pNext = f2.pNext;
        f2.pNext = &meshFeatures;
    }

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR structures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR queries{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR fetch{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR pipelines{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    if (accelerationStructures) {
        f12.bufferDeviceAddress = VK_TRUE;
        structures.accelerationStructure = VK_TRUE;
        queries.rayQuery = VK_TRUE;
        pipelines.rayTracingPipeline = VK_TRUE;
        fetch.rayTracingPositionFetch = VK_TRUE;
        f11.pNext = &f12;
        f12.pNext = &structures;
        void** next = &structures.pNext;
        if (rayQuery) *next = &queries, next = &queries.pNext;
        if (rayTracing) *next = &pipelines, next = &pipelines.pNext;
        if (positionFetch) *next = &fetch;
    }

    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &f2;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    std::vector<const char*> deviceExtensions;
    if (options.canPresent) deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (portabilitySubset) deviceExtensions.push_back(kPortabilitySubset);
    if (accelerationStructures) {
        deviceExtensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        deviceExtensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    }
    if (rayQuery) deviceExtensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    if (rayTracing) deviceExtensions.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    if (positionFetch) deviceExtensions.push_back(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
    if (meshShader) deviceExtensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
    deviceInfo.enabledExtensionCount = (uint32_t)deviceExtensions.size();
    deviceInfo.ppEnabledExtensionNames = deviceExtensions.data();
    check(vkCreateDevice(physical, &deviceInfo, nullptr, &device), "creating the Vulkan device");
    volkLoadDevice(device);
    vkGetDeviceQueue(device, queueFamily, 0, &queue);

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = queueFamily;
    check(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool), "creating the command pool");

    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(device, &fenceInfo, nullptr, &fence_), "creating the fence");
}

Gpu::~Gpu() {
    if (device) {
        vkDeviceWaitIdle(device);
        vkDestroyFence(device, fence_, nullptr);
        vkDestroyCommandPool(device, commandPool, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    if (messenger_) vkDestroyDebugUtilsMessengerEXT(instance, messenger_, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
}

uint32_t Gpu::memoryType(uint32_t typeBits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
        if ((typeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & flags) == flags)
            return i;
    throw GpuError("no suitable memory type");
}

// Gives a buffer its memory. One that is used by its address needs memory
// that was asked for with that in mind.
void Gpu::allocate(Buffer& b, VkBufferUsageFlags usage, uint32_t memoryType, VkDeviceSize size) {
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = size;
    alloc.memoryTypeIndex = memoryType;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) alloc.pNext = &flags;
    check(vkAllocateMemory(device, &alloc, nullptr, &b.memory), "allocating buffer memory");
    check(vkBindBufferMemory(device, b.buffer, b.memory, 0), "binding buffer memory");
}

Buffer Gpu::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool readBack) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    check(vkCreateBuffer(device, &info, nullptr, &b.buffer), "creating a buffer");

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buffer, &req);
    const VkMemoryPropertyFlags mappable =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool chosen = false;
    uint32_t type = 0;
    if (readBack) {
        // Not every device has a cached type that is also coherent; without one
        // the plain mappable type still works, only slower.
        VkPhysicalDeviceMemoryProperties memory;
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        const VkMemoryPropertyFlags cached = mappable | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t i = 0; i < memory.memoryTypeCount && !chosen; i++)
            if ((req.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & cached) == cached) {
                type = i;
                chosen = true;
            }
    }
    if (!chosen) type = memoryType(req.memoryTypeBits, mappable);
    allocate(b, usage, type, req.size);
    check(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "mapping a buffer");
    memset(b.mapped, 0, size);
    return b;
}

Buffer Gpu::createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    check(vkCreateBuffer(device, &info, nullptr, &b.buffer), "creating a buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buffer, &req);
    allocate(b, usage, memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), req.size);
    return b;
}

VkDeviceAddress Gpu::address(const Buffer& buffer) {
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buffer.buffer;
    return vkGetBufferDeviceAddress(device, &info);
}

Image Gpu::createImage(uint32_t width, uint32_t height, uint32_t layers, VkFormat format,
                       VkImageUsageFlags usage, VkImageAspectFlags aspect, bool arrayView) {
    Image im;
    im.format = format;
    im.width = width;
    im.height = height;
    im.layers = layers;
    im.aspect = aspect;

    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = 1;
    info.arrayLayers = layers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(device, &info, nullptr, &im.image), "creating an image");

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, im.image, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(device, &alloc, nullptr, &im.memory), "allocating image memory");
    check(vkBindImageMemory(device, im.image, im.memory, 0), "binding image memory");

    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = im.image;
    view.viewType = arrayView ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = {aspect, 0, 1, 0, layers};
    check(vkCreateImageView(device, &view, nullptr, &im.view), "creating an image view");
    return im;
}

void Gpu::destroy(Buffer& b) {
    if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(device, b.memory, nullptr);
    b = {};
}

void Gpu::destroy(Image& im) {
    if (im.view) vkDestroyImageView(device, im.view, nullptr);
    if (im.image) vkDestroyImage(device, im.image, nullptr);
    if (im.memory) vkFreeMemory(device, im.memory, nullptr);
    im = {};
}

VkCommandBuffer Gpu::beginCommands() {
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = commandPool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device, &alloc, &cmd), "allocating a command buffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &begin), "beginning a command buffer");
    return cmd;
}

void Gpu::endCommands(VkCommandBuffer cmd) {
    check(vkEndCommandBuffer(cmd), "ending a command buffer");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check(vkQueueSubmit(queue, 1, &submit, fence_), "submitting commands");
    // A frame is often done in a fraction of a millisecond, and sleeping until
    // the driver wakes this thread can take far longer than that: an RTX 5090
    // was waited on for 4.4 ms per frame that took it 0.3 ms. So keep asking
    // for a short while first, and sleep only for work that takes longer.
    using Clock = std::chrono::steady_clock;
    const Clock::time_point asked = Clock::now();
    VkResult done = vkGetFenceStatus(device, fence_);
    while (done == VK_NOT_READY && Clock::now() - asked < std::chrono::milliseconds(2)) {
        std::this_thread::yield();
        done = vkGetFenceStatus(device, fence_);
    }
    if (done == VK_NOT_READY) done = vkWaitForFences(device, 1, &fence_, VK_TRUE, UINT64_MAX);
    check(done, "waiting for the GPU");
    check(vkResetFences(device, 1, &fence_), "resetting the fence");
    vkFreeCommandBuffers(device, commandPool, 1, &cmd);
}

GpuTimer::GpuTimer(Gpu& gpu, uint32_t maxMarks) : gpu_(gpu), capacity_(maxMarks + 1) {
    if (!gpu_.timestampBits) return;
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = capacity_;
    check(vkCreateQueryPool(gpu_.device, &info, nullptr, &pool_), "creating the timestamp queries");
}

GpuTimer::~GpuTimer() {
    if (pool_) vkDestroyQueryPool(gpu_.device, pool_, nullptr);
}

void GpuTimer::begin(VkCommandBuffer cmd) {
    used_ = 0;
    if (!pool_) return;
    vkCmdResetQueryPool(cmd, pool_, 0, capacity_);
    mark(cmd);
}

void GpuTimer::mark(VkCommandBuffer cmd) {
    if (!pool_ || used_ == capacity_) return;
    // At the end of the pipeline: when everything recorded so far is done.
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, used_++);
}

std::vector<double> GpuTimer::read() {
    std::vector<double> out;
    if (!pool_ || used_ < 2) return out;
    std::vector<uint64_t> ticks(used_);
    VkResult result = vkGetQueryPoolResults(gpu_.device, pool_, 0, used_, used_ * sizeof(uint64_t), ticks.data(),
                                            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result != VK_SUCCESS) return out;
    const uint64_t mask = gpu_.timestampBits >= 64 ? ~0ull : (1ull << gpu_.timestampBits) - 1;
    const double msPerTick = gpu_.properties.limits.timestampPeriod * 1e-6;
    for (uint32_t i = 1; i < used_; i++) out.push_back((double)((ticks[i] - ticks[i - 1]) & mask) * msPerTick);
    return out;
}

void transition(VkCommandBuffer cmd, const Image& image, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = from == VK_IMAGE_LAYOUT_UNDEFINED
                                ? 0
                                : VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image.image;
    barrier.subresourceRange = {image.aspect, 0, 1, 0, image.layers};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace gpuspy
