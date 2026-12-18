// One pass: renders one shader on one mesh into an offscreen target, or runs
// one compute shader over a grid of the target's size, and reads back the
// colour image and every watched value.
#pragma once
#include "gpu.h"
#include "mesh.h"
#include "shader.h"

#include <map>
#include <set>
#include <string>
#include <vector>

namespace gpuspy {

struct TextureData {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgba; // 8 bits per channel
    bool srgb = true;
};

// What sampling a texture outside 0..1 gives: the texture again, or its edge.
enum class Wrap { Repeat, Clamp };

enum class CullMode { None, Back, Front };
enum class ColorFormat { Rgba8, Rgba8Srgb, Rgba32f };

struct RenderSettings {
    uint32_t width = 512, height = 512;
    // A compute shader cannot write to an sRGB image: its target is rgba32f
    // unless this says rgba8, or the shader's RWTexture2D names a format.
    ColorFormat colorFormat = ColorFormat::Rgba8Srgb;
    CullMode cull = CullMode::Back;
    float clearColor[4] = {0, 0, 0, 1};
    bool wireframe = false; // draw the edges of the triangles instead of filling them
    // How deep rays go when shaders trace them: 1 for rays from the ray
    // generation shader alone, 2 when what they hit traces more. 0: 3, or as
    // deep as the device goes if that is less.
    uint32_t rayDepth = 0;
    // Shader vertex input name -> mesh stream name, for inputs that cannot be
    // matched automatically.
    std::map<std::string, std::string> vertexMap;
};

// Value kinds written by gpuspy.slang.
enum class WatchKind : uint32_t { None = 0, Float = 1, Int = 2, Uint = 3, Bool = 4, Trigger = 5 };

struct WatchResult {
    Watch watch;
    WatchKind kind = WatchKind::None; // None when no pixel executed the watch
    uint32_t components = 0;
    std::vector<float> values;    // width * height * 4
    std::vector<uint8_t> covered; // width * height, 1 where the watch was executed
};

struct Frame {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> color;    // RGBA8 targets: the stored bytes
    std::vector<float> colorFloat; // RGBA32F targets
    std::vector<WatchResult> watches;
    // The mesh drawn where a watch puts it, for the watches that were asked
    // for (see Renderer::setShapeViews): the colours the fragment shader gave
    // it there, as `color` or `colorFloat` have them.
    struct Shape {
        size_t watch = 0; // its place in `watches`
        std::vector<uint8_t> color;
        std::vector<float> colorFloat;
    };
    std::vector<Shape> shapes;
};

// One pixel of a rendered frame: its colour and the value of every watch.
struct PixelProbe {
    bool floatColor = false;
    uint8_t color[4] = {0, 0, 0, 0};    // RGBA8 targets: the stored bytes
    float colorFloat[4] = {0, 0, 0, 0}; // RGBA32F targets
    std::vector<float> values;          // 4 per watch
    std::vector<uint8_t> covered;       // per watch: 1 where it ran at this pixel
};

class Renderer {
public:
    // `mesh` is not looked at for a compute shader.
    Renderer(Gpu& gpu, const ShaderProgram& program, const MeshData& mesh,
             const RenderSettings& settings);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // Sets a value inside a uniform buffer or the push constants by its path
    // ("camera.viewProj"). Matrices are given row by row. Throws when the path
    // does not exist or the number of values does not match the type.
    void setUniform(const std::string& path, const std::vector<double>& values);
    // `wrap` is used where the shader samples the texture through a Sampler2D;
    // a Texture2D is sampled with whichever SamplerState the shader picks.
    void setTexture(const std::string& name, const TextureData& texture, Wrap wrap = Wrap::Repeat);
    // Binds an image owned by someone else, typically colorTarget() or
    // depthTarget() of a renderer that runs earlier in the frame. That
    // renderer has to outlive this one's use of it.
    void setTexture(const std::string& name, const Image& image, Wrap wrap = Wrap::Repeat);
    // How many groups of the task shader, or of the mesh shader when there
    // is none, a draw starts. One until told otherwise.
    void setMeshGroups(uint32_t groups);
    uint32_t meshGroups() const { return meshGroups_; }
    // Fills a StructuredBuffer: `bytes` of elements laid out as the shader
    // declares them (see buffers.h). Until then it holds one element of zeros.
    void setBuffer(const std::string& name, const void* data, size_t bytes);
    // Says what the rays traced through a RaytracingAccelerationStructure can
    // hit. Every one the shader has needs this before the first draw(), and
    // the structure has to outlive the renderer's use of it.
    void setRays(const std::string& name, VkAccelerationStructureKHR structure);
    // Chooses how a SamplerState wraps. Every sampler filters linearly.
    void setSampler(const std::string& name, Wrap wrap);

    // What draw() draws into. After draw() both can be sampled. A compute
    // shader has no depth target; its colour target is the RWTexture2D it
    // writes to.
    const Image& colorTarget() const { return color_; }
    const Image& depthTarget() const { return depth_; }
    bool compute() const { return program_.compute(); }
    // Fills its picture cell by cell (a compute or a ray generation shader)
    // rather than drawing a mesh: there is no depth target then.
    bool grid() const { return program_.grid(); }
    uint32_t rayDepth() const { return rayDepth_; }
    // How many groups of threads draw() runs along x and y.
    uint32_t groupsX() const { return (settings_.width + program_.threads[0] - 1) / program_.threads[0]; }
    uint32_t groupsY() const { return (settings_.height + program_.threads[1] - 1) / program_.threads[1]; }
    const ShaderProgram& program() const { return program_; }

    // Each of these records commands and leaves submitting them to the caller,
    // so that a whole frame, all its passes included, can go to the GPU at once.
    //
    // draw() renders the frame (or runs the compute shader) and leaves it on
    // the GPU: the colour and depth targets readable as textures, the watch
    // images in the GENERAL layout.
    void draw(VkCommandBuffer cmd);
    // Copies the frame drawn last to the CPU, every pixel of every watch.
    // frame() returns the copy once the commands have run.
    void copyFrame(VkCommandBuffer cmd);
    Frame frame();
    // The same for a single pixel. One outside the target reads as zeros.
    void copyPixel(VkCommandBuffer cmd, uint32_t x, uint32_t y);
    PixelProbe pixel();

    // copyPixel() and pixel() with a submit of their own in between.
    PixelProbe probe(uint32_t x, uint32_t y);

    // The watch images, one layer per watch; empty images when the shader
    // watches nothing. Values are RGBA32F; meta is (kind << 8) | components,
    // 0 where the watch did not run.
    const Image& watchValues() const { return watchValues_; }
    const Image& watchMeta() const { return watchMeta_; }
    // Draws the edges of the triangles instead of filling them, from the next
    // frame on. False, and nothing changes, on a device that cannot, and for
    // a compute shader, which draws no triangles.
    bool setWireframe(bool on);
    // Draws the mesh where a watch of the carrier puts each vertex, seen with
    // the camera whose 16 numbers `rows` has, from the next frame on. `slot`
    // is ShaderProgram::shapeSlot() of the watch; -1 goes back to where the
    // shader puts the mesh.
    void setShape(int slot, const float* rows);
    // Pictures of the mesh drawn where watches of the carrier put it, made
    // next to every frame from the next one on and without changing it: one
    // for each entry, which names a watch by its place in the program's list
    // and gives the 16 numbers of the camera it is seen with. A watch that
    // cannot be a shape (shapeSlot() < 0) gets none. `kAsDrawn` in place of a
    // watch asks for the mesh where the shader puts it, which is of use while
    // setShape() has the frame itself drawn as a shape.
    static constexpr size_t kAsDrawn = (size_t)-1;
    struct ShapeView {
        size_t watch = 0;
        float rows[16] = {};
    };
    void setShapeViews(const std::vector<ShapeView>& views);
    size_t shapeViewCount() const { return shapeViewCount_; }
    size_t shapeViewWatch(size_t i) const { return shapeTargets_[i].watch; }
    // Readable as a texture once a frame has been drawn, like colorTarget().
    const Image& shapeViewImage(size_t i) const { return shapeTargets_[i].color; }
    bool wireframe() const { return wireframe_; }

    // As asked for, except for the colour format of a compute shader's target.
    const RenderSettings& settings() const { return settings_; }

    // False when the shader writes depth itself. Watches then record the last
    // fragment drawn at each pixel rather than the visible one.
    bool watchesVisibleFragmentOnly() const {
        return twoPass_ || program_.watches.empty() || program_.grid();
    }

private:
    struct BufferParam {
        const ShaderParam* param;
        Buffer buffer;              // uniform buffers
        std::vector<uint8_t> bytes; // push constants
    };

    VkPipeline createPipeline(VkShaderModule fragment, VkCompareOp depthCompare, bool depthWrite,
                              bool colorWrite, bool lines);
    void createPipelines(bool lines);
    void createComputePipeline();
    void createRayPipeline();
    void drawCompute(VkCommandBuffer cmd);
    void clearWatches(VkCommandBuffer cmd);
    void writeTextureDescriptor(const ShaderParam& param, VkImageView view, Wrap wrap);
    void writeSamplerDescriptor(const ShaderParam& param, Wrap wrap);
    void destroyAll();

    Gpu& gpu_;
    ShaderProgram program_;
    RenderSettings settings_;
    VkFormat colorFormat_ = VK_FORMAT_UNDEFINED;
    VkShaderStageFlags stages_ = 0;       // the stages the shader's inputs are for

    Image color_, depth_, watchValues_, watchMeta_;
    Buffer colorReadback_, valuesReadback_, metaReadback_; // made by the first copyFrame()
    Buffer probeReadback_;                                 // made by the first copyPixel()
    bool probeInside_ = false;                             // the pixel copied last was inside the target
    Buffer spyEnabled_, spyDisabled_;
    // What a shape view is drawn into and with: a picture, and gpuspy's
    // parameters saying which watch and which camera.
    struct ShapeTarget {
        size_t watch = 0;
        Image color;
        Buffer params, readback;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };
    std::vector<ShapeTarget> shapeTargets_; // the first shapeViewCount_ are in use
    size_t shapeViewCount_ = 0;
    VkDescriptorPool shapePool_ = VK_NULL_HANDLE;

    std::vector<VkDescriptorSetLayout> setLayouts_;
    std::vector<VkDescriptorSet> sets_; // by set index; null for unused sets
    VkDescriptorSet spySetEnabled_ = VK_NULL_HANDLE, spySetDisabled_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule vertexModule_ = VK_NULL_HANDLE, fragmentModule_ = VK_NULL_HANDLE;
    VkShaderModule hullModule_ = VK_NULL_HANDLE, domainModule_ = VK_NULL_HANDLE; // with tessellation
    VkShaderModule geometryModule_ = VK_NULL_HANDLE;
    VkShaderModule meshModule_ = VK_NULL_HANDLE, taskModule_ = VK_NULL_HANDLE;
    uint32_t meshGroups_ = 1;
    std::set<std::string> unplaced_; // acceleration structures setRays() was not called for yet
    VkShaderModule fragmentEarlyModule_ = VK_NULL_HANDLE;
    VkShaderModule computeModule_ = VK_NULL_HANDLE;
    // For shaders that trace rays: a module each, and the table of which
    // runs when, in its three parts.
    std::vector<VkShaderModule> rayModules_;
    Buffer rayTable_;
    VkStridedDeviceAddressRegionKHR rayGeneration_{}, rayMiss_{}, rayHit_{};
    uint32_t rayDepth_ = 0;
    VkPipeline pipeline_ = VK_NULL_HANDLE;        // the only pipeline, or the watch pass
    VkPipeline depthPipeline_ = VK_NULL_HANDLE;   // depth pre-pass when watching
    // The same two drawing edges; made when wireframe is first asked for.
    VkPipeline linePipeline_ = VK_NULL_HANDLE, lineDepthPipeline_ = VK_NULL_HANDLE;
    bool wireframe_ = false;
    bool twoPass_ = false;
    VkSampler sampler_ = VK_NULL_HANDLE;      // repeats
    VkSampler clampSampler_ = VK_NULL_HANDLE;
    Image whiteTexture_;
    std::map<std::string, Image> textures_;

    std::vector<BufferParam> buffers_;
    std::map<std::string, Buffer> lists_; // what each StructuredBuffer holds
    const ShaderParam* pushConstants_ = nullptr;

    std::vector<Buffer> vertexBuffers_;
    std::vector<VkVertexInputBindingDescription> vertexBindings_;
    std::vector<VkVertexInputAttributeDescription> vertexAttributes_;
    Buffer indexBuffer_;
    uint32_t indexCount_ = 0;
};

} // namespace gpuspy
