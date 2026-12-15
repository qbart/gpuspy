// gpuspy_inspect.slang - gpuspy's own compute shaders. They look at what a pass
// rendered without copying it to the CPU: statsMain reduces every watch to
// statistics, the preview shaders turn a watch or a float colour target into
// the 8-bit picture the preview window shows.
//
// The CPU versions of the same work are computeStats, previewPixels and
// colorPixels in src/capture.cpp. `gpuspy check` compares the two.

[[vk::binding(0, 0)]] [format("rgba32f")] RWTexture2DArray<float4> watchValues;
[[vk::binding(1, 0)]] [format("r32ui")]   RWTexture2DArray<uint>   watchMeta;

// What one row of one watch layer adds up to. The CPU merges the rows.
struct RowStats
{
    uint covered;   // pixels that ran the watch
    uint nanCount;  // components that are NaN
    uint infCount;  // components that are infinite
    uint fired;     // pixels whose first component is not zero
    uint meta;      // (kind << 8) | components of a covered pixel, 0 if none
    uint unused0;
    uint unused1;
    uint unused2;
    uint4  finite;  // per component: how many finite values
    float4 lo;      // per component, over finite values
    float4 hi;
    float4 sum;
};

[[vk::binding(2, 0)]] RWStructuredBuffer<RowStats> rowStats;
[[vk::binding(3, 0)]] [format("rgba8")] RWTexture2D<float4> picture;
[[vk::binding(4, 0)]] Texture2D<float4> floatColor;

struct InspectParams
{
    uint  width;
    uint  height;
    uint  layers;   // statsMain: number of watch layers
    uint  layer;    // previewWatchMain: the layer to show
    float lo;       // previewWatchMain: value shown as black
    float span;     // previewWatchMain: lo + span is shown as white
};

[[vk::push_constant]] InspectParams params;

static const uint kInfinityBits = 0x7f800000u;

// One invocation per row and layer: x is the row, y the layer.
[shader("compute")]
[numthreads(64, 1, 1)]
void statsMain(uint3 id : SV_DispatchThreadID)
{
    uint y = id.x, layer = id.y;
    if (y >= params.height || layer >= params.layers) return;

    RowStats s;
    s.covered = 0; s.nanCount = 0; s.infCount = 0; s.fired = 0;
    s.meta = 0; s.unused0 = 0; s.unused1 = 0; s.unused2 = 0;
    s.finite = uint4(0, 0, 0, 0);
    s.lo = float4(0, 0, 0, 0);
    s.hi = float4(0, 0, 0, 0);
    s.sum = float4(0, 0, 0, 0);
    float4 lost = float4(0, 0, 0, 0); // what rounding dropped from the sum so far (Kahan)

    for (uint x = 0; x < params.width; x++)
    {
        int3 at = int3(int(x), int(y), int(layer));
        uint m = watchMeta[at];
        if (m == 0) continue;
        float4 v = watchValues[at];
        // Bit tests rather than isnan and isinf, which a driver may assume
        // away. The sign bit is dropped first.
        uint4 bits = asuint(v) & 0x7fffffffu;
        uint n = min(m & 0xffu, 4u);
        s.meta = m;
        s.covered++;
        if (bits.x != 0) s.fired++; // anything but +0 and -0, NaN included
        for (uint c = 0; c < n; c++)
        {
            if (bits[c] > kInfinityBits) { s.nanCount++; continue; }
            if (bits[c] == kInfinityBits) { s.infCount++; continue; }
            float f = v[c];
            if (s.finite[c] == 0) { s.lo[c] = f; s.hi[c] = f; }
            else { s.lo[c] = min(s.lo[c], f); s.hi[c] = max(s.hi[c], f); }
            // `precise` keeps the compiler and the driver from simplifying
            // the correction away: algebraically it is always zero.
            precise float term = f - lost[c];
            precise float next = s.sum[c] + term;
            precise float correction = (next - s.sum[c]) - term;
            lost[c] = correction;
            s.sum[c] = next;
            s.finite[c]++;
        }
    }
    rowStats[layer * params.height + y] = s;
}

// Same picture as previewPixels: transparent where the watch did not run,
// magenta for NaN and infinity, otherwise lo..lo+span as black..white, or as
// red, green and blue for vectors.
[shader("compute")]
[numthreads(8, 8, 1)]
void previewWatchMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.width || id.y >= params.height) return;
    int3 at = int3(int(id.x), int(id.y), int(params.layer));
    uint m = watchMeta[at];
    if (m == 0) { picture[id.xy] = float4(0, 0, 0, 0); return; }

    float4 v = watchValues[at];
    uint4 bits = asuint(v) & 0x7fffffffu;
    uint n = min(m & 0xffu, 4u);
    bool bad = false;
    for (uint c = 0; c < n; c++) bad = bad || bits[c] >= kInfinityBits;
    if (bad) { picture[id.xy] = float4(1, 0, 1, 1); return; }

    float3 shown = float3(0, 0, 0);
    for (uint c = 0; c < 3; c++)
        if (c < n) shown[c] = (v[c] - params.lo) / params.span;
    if (n == 1) shown = shown.xxx;
    picture[id.xy] = float4(saturate(shown), 1);
}

float linearToSrgb(float v)
{
    v = saturate(v);
    return v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

// Same picture as colorPixels for a float colour target: linear to sRGB.
[shader("compute")]
[numthreads(8, 8, 1)]
void previewColorMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.width || id.y >= params.height) return;
    float4 c = floatColor.Load(int3(int(id.x), int(id.y), 0));
    picture[id.xy] = float4(linearToSrgb(c.r), linearToSrgb(c.g), linearToSrgb(c.b), saturate(c.a));
}
