// gpuspy.slang - instrumentation macros for shaders run in the gpuspy playground.
//
//   WATCH(albedo);                    // record this value for every pixel
//   WATCH_AS("lit", albedo * ndotl);  // same, with an explicit name
//   CAPTURE_IF(any(isnan(color)));    // capture the frame if true for any pixel
//
// gpuspy puts this file in front of the shader it runs, so the shader needs
// no #include for the macros to work there.
//
// Add  #include "gpuspy.slang"  yourself in two cases:
//   - the same shader is also compiled outside gpuspy (your engine's build).
//     Without GPUSPY defined the macros expand to nothing, so they can stay
//     in the source; copy this file next to your shaders for that.
//   - the macros are used inside a module that is brought in with `import`,
//     because macros do not cross module boundaries.
//
// Limits for now: fragment shaders only. Each watch keeps one value per pixel,
// so inside a loop the last iteration wins, and a watch in a branch only has
// a value where the branch ran.

#ifndef GPUSPY_SLANG
#define GPUSPY_SLANG

#ifndef GPUSPY

#define WATCH(x)
#define WATCH_AS(name, x)
#define CAPTURE_IF(cond)

#else

// The host compiles twice: once to discover the watches and the descriptor
// sets in use, then again with these two defined.
#ifndef GPUSPY_SET
#define GPUSPY_SET 31
#endif
#ifndef GPUSPY_INDEX_TABLE
#define GPUSPY_INDEX_TABLE 0xffffffffu      // expression over `h`: key hash -> layer
#endif

struct GpuspyParams
{
    uint enabled;       // 0 during the depth pre-pass
    uint layerCount;
};

[[vk::binding(0, GPUSPY_SET)]] ConstantBuffer<GpuspyParams> gpuspy_params;
[[vk::binding(1, GPUSPY_SET)]] [format("rgba32f")] RWTexture2DArray<float4> gpuspy_values;
[[vk::binding(2, GPUSPY_SET)]] [format("r32ui")]   RWTexture2DArray<uint>   gpuspy_meta;

// Value kinds, stored in gpuspy_meta as (kind << 8) | componentCount.
static const uint kGpuspyFloat   = 1;
static const uint kGpuspyInt     = 2;
static const uint kGpuspyUint    = 3;
static const uint kGpuspyBool    = 4;
static const uint kGpuspyTrigger = 5;

uint gpuspyLayerOf(uint h)
{
    return GPUSPY_INDEX_TABLE;
}

[require(fragment)]
float4 gpuspyFragCoord()
{
    return spirv_asm { result:$$float4 = OpLoad builtin(FragCoord:float4); };
}

void gpuspyStore(uint keyHash, uint kind, uint components, float4 value)
{
    if (gpuspy_params.enabled == 0) return;
    uint layer = gpuspyLayerOf(keyHash);
    if (layer >= gpuspy_params.layerCount) return;
    int3 at = int3(int2(gpuspyFragCoord().xy), int(layer));
    gpuspy_values[at] = value;
    gpuspy_meta[at]   = (kind << 8) | components;
}

void gpuspyWatch(uint k, float  v) { gpuspyStore(k, kGpuspyFloat, 1, float4(v, 0, 0, 0)); }
void gpuspyWatch(uint k, float2 v) { gpuspyStore(k, kGpuspyFloat, 2, float4(v, 0, 0)); }
void gpuspyWatch(uint k, float3 v) { gpuspyStore(k, kGpuspyFloat, 3, float4(v, 0)); }
void gpuspyWatch(uint k, float4 v) { gpuspyStore(k, kGpuspyFloat, 4, v); }
void gpuspyWatch(uint k, int    v) { gpuspyStore(k, kGpuspyInt, 1, float4(v, 0, 0, 0)); }
void gpuspyWatch(uint k, int2   v) { gpuspyStore(k, kGpuspyInt, 2, float4(v, 0, 0)); }
void gpuspyWatch(uint k, int3   v) { gpuspyStore(k, kGpuspyInt, 3, float4(v, 0)); }
void gpuspyWatch(uint k, int4   v) { gpuspyStore(k, kGpuspyInt, 4, float4(v)); }
void gpuspyWatch(uint k, uint   v) { gpuspyStore(k, kGpuspyUint, 1, float4(v, 0, 0, 0)); }
void gpuspyWatch(uint k, uint2  v) { gpuspyStore(k, kGpuspyUint, 2, float4(v, 0, 0)); }
void gpuspyWatch(uint k, uint3  v) { gpuspyStore(k, kGpuspyUint, 3, float4(v, 0)); }
void gpuspyWatch(uint k, uint4  v) { gpuspyStore(k, kGpuspyUint, 4, float4(v)); }
void gpuspyWatch(uint k, bool   v) { gpuspyStore(k, kGpuspyBool, 1, float4(v ? 1.0 : 0.0, 0, 0, 0)); }

void gpuspyTrigger(uint k, bool v) { gpuspyStore(k, kGpuspyTrigger, 1, float4(v ? 1.0 : 0.0, 0, 0, 0)); }

// Keys are strings of the form "<kind>|<line>|<name>". Slang hashes them at
// compile time and lists them in the reflection data, which is how the host
// learns what the shader watches.
#define GPUSPY_STR(s) #s
#define GPUSPY_KEY(kind, line, name) GPUSPY_STR(kind|line|name)

#define WATCH(x)          gpuspyWatch(getStringHash(GPUSPY_KEY(watch, __LINE__, x)), x)
#define WATCH_AS(name, x) gpuspyWatch(getStringHash(GPUSPY_KEY(named, __LINE__, name)), x)
#define CAPTURE_IF(cond)  gpuspyTrigger(getStringHash(GPUSPY_KEY(trigger, __LINE__, cond)), cond)

#endif // GPUSPY
#endif // GPUSPY_SLANG
