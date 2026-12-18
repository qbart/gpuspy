// gpuspy.slang - instrumentation macros for shaders run in the gpuspy playground.
//
//   WATCH(albedo);                    // record this value for every pixel
//   WATCH_AS("lit", albedo * ndotl);  // same, with an explicit name
//   CAPTURE_IF(any(isnan(color)));    // capture the frame if true for any pixel
//   WATCH_SHAPE(world);               // a position: also show the mesh drawn there
//   WATCH_SHAPE_AS("skewed", p);      // same, with an explicit name
//   WATCH_SHAPE_AT(v, world);         // in a mesh shader: the position of its vertex v
//   WATCH_SHAPE_AT_AS(v, "skewed", p);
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
// In a compute shader a watch is kept for every cell of the grid the shader
// runs over: x and y of SV_DispatchThreadID, as far as the pass's size goes.
//
// A watch in the vertex shader (or a function it calls) shows the value as
// the pixels receive it, and only where the triangle is visible: a float
// blended across each triangle, the way any output of the vertex shader is;
// an int, uint or bool as the triangle's first vertex had it. With
// tessellation the same goes for the domain shader, whose triangles are the
// small ones it is run for; the vertex and the hull shader then cannot watch.
//
// In shaders that trace rays (ray generation, miss, closest hit, any hit) a
// watch is kept for the pixel the ray was launched for. A ray that bounces
// runs the same shaders again for the same pixel: the last value stays.
//
// Limits for now: each watch keeps one value per pixel or cell, so inside a
// loop the last iteration wins, and a watch in a branch only has a value
// where the branch ran.

#ifndef GPUSPY_SLANG
#define GPUSPY_SLANG

#ifndef GPUSPY

#define WATCH(x)
#define WATCH_AS(name, x)
#define CAPTURE_IF(cond)
#define WATCH_SHAPE(x)
#define WATCH_SHAPE_AS(name, x)
#define WATCH_SHAPE_AT(vertex, x)
#define WATCH_SHAPE_AT_AS(vertex, name, x)

#else

// The host compiles twice: once with GPUSPY_PROBE to discover the watches,
// the stage each is in and the descriptor sets in use, then again with these
// defined:
//   GPUSPY_SET                 descriptor set of the watch images
//   GPUSPY_INDEX_TABLE         expression over `h`: key hash -> layer
// and, when the vertex stage watches anything:
//   GPUSPY_VERTEX_WATCHES      how many watches it has
//   GPUSPY_VERTEX_SLOT_TABLE   expression over `h`: key hash -> 0..count-1
//   GPUSPY_VERTEX_LAYER_TABLE  expression over `s`: that number -> layer
#ifndef GPUSPY_SET
#define GPUSPY_SET 31
#endif
#ifndef GPUSPY_INDEX_TABLE
#define GPUSPY_INDEX_TABLE 0xffffffffu
#endif

struct GpuspyParams
{
    uint enabled;       // 0 during the depth pre-pass
    uint layerCount;
    uint shape;         // 1 + the number of the vertex stage's watch the mesh is drawn at; 0: where the shader puts it
    uint unused;
    float4 shapeRows[4]; // the camera a shape is seen with, row by row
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

// Writes one watch at the pixel being shaded.
void gpuspyStoreLayer(uint layer, uint meta, float4 value)
{
    if (gpuspy_params.enabled == 0) return;
    if (layer >= gpuspy_params.layerCount) return;
    int3 at = int3(int2(gpuspyFragCoord().xy), int(layer));
    gpuspy_values[at] = value;
    gpuspy_meta[at]   = meta;
}

// A compute shader has no pixels; its watches are kept per cell of the grid
// it runs over, the cell being x and y of the thread's id. Threads with
// another z than 0 would share a cell with one that has, so they keep none.
[require(compute)]
uint3 gpuspyThreadId()
{
    return spirv_asm { result:$$uint3 = OpLoad builtin(GlobalInvocationId:uint3); };
}

void gpuspyStoreCell(uint layer, uint meta, float4 value)
{
    if (layer >= gpuspy_params.layerCount) return;
    uint3 id = gpuspyThreadId();
    // Groups of threads can reach past the edge of the grid.
    uint width, height, layers;
    gpuspy_values.GetDimensions(width, height, layers);
    if (id.x >= width || id.y >= height || id.z != 0) return;
    int3 at = int3(int2(id.xy), int(layer));
    gpuspy_values[at] = value;
    gpuspy_meta[at]   = meta;
}

// Shaders that trace rays keep their watches for the pixel the ray was
// launched for, wherever the ray has got to: a hit or a miss shader of a
// bounce writes to the same place, and the last to write is what is kept.
void gpuspyStoreRay(uint layer, uint meta, float4 value)
{
    if (layer >= gpuspy_params.layerCount) return;
    uint3 id = DispatchRaysIndex();
    uint width, height, layers;
    gpuspy_values.GetDimensions(width, height, layers);
    if (id.x >= width || id.y >= height || id.z != 0) return;
    int3 at = int3(int2(id.xy), int(layer));
    gpuspy_values[at] = value;
    gpuspy_meta[at]   = meta;
}

#ifdef GPUSPY_VERTEX_WATCHES

// What the vertex stage watched, on its way to the pixels. The host adds an
// entry point around the shader's own for each stage: the vertex one outputs
// this, the fragment one receives it and writes it to the watch images.
struct GpuspyVaryings
{
    // Every value twice: blended across the triangle, which is right for
    // floats, and as the triangle's first vertex had it, for whole numbers and
    // bools. Which of the two is used depends on the kind.
    float4 blended[GPUSPY_VERTEX_WATCHES];
    nointerpolation float4 first[GPUSPY_VERTEX_WATCHES];
    // (kind << 8) | components for each, four to a vector; 0 where the watch
    // did not run. Also that of the first vertex.
    nointerpolation uint4 meta[(GPUSPY_VERTEX_WATCHES + 3) / 4];
};

static GpuspyVaryings gpuspy_varyings;

uint gpuspyVertexSlotOf(uint h)  { return GPUSPY_VERTEX_SLOT_TABLE; }
uint gpuspyVertexLayerOf(uint s) { return GPUSPY_VERTEX_LAYER_TABLE; }

void gpuspyVertexBegin()
{
    gpuspy_varyings = (GpuspyVaryings)0;
}

void gpuspyStoreVaryings(GpuspyVaryings v)
{
    for (uint s = 0; s < GPUSPY_VERTEX_WATCHES; s++)
    {
        uint meta = v.meta[s / 4][s % 4];
        if (meta == 0) continue;
        bool blend = (meta >> 8) == kGpuspyFloat;
        gpuspyStoreLayer(gpuspyVertexLayerOf(s), meta, blend ? v.blended[s] : v.first[s]);
    }
}

// A shape: the mesh drawn where one of these watches puts each vertex rather
// than where the shader does, seen with the pass's camera. The host's entry
// point passes the shader's position through this. A float4 is divided by its
// w, a float2 lies flat at z = 0; a vertex the watch did not run for is left
// out, with its triangles.
float4 gpuspyShapePoint(uint components, float4 value)
{
    float4 point = float4(value.xy, components > 2 ? value.z : 0.0, 1.0);
    if (components == 4) point.xyz /= value.w;
    return float4(dot(gpuspy_params.shapeRows[0], point), dot(gpuspy_params.shapeRows[1], point),
                  dot(gpuspy_params.shapeRows[2], point), dot(gpuspy_params.shapeRows[3], point));
}

float4 gpuspyShapePosition(float4 position)
{
    uint shape = gpuspy_params.shape;
    if (shape == 0 || shape > GPUSPY_VERTEX_WATCHES) return position;
    uint slot = shape - 1;
    uint meta = gpuspy_varyings.meta[slot / 4][slot % 4];
    uint components = meta & 0xff;
    if (meta == 0) return float4(asfloat(0x7fc00000u));
    if ((meta >> 8) != kGpuspyFloat || components < 2) return position;
    return gpuspyShapePoint(components, gpuspy_varyings.blended[slot]);
}

#ifdef GPUSPY_GEOMETRY_STREAMS

// A geometry shader hands its vertices over through a stream, so what it
// watched travels with each vertex as it is appended: the host's entry point
// takes a stream of these, and the shader's own gets one of the streams below
// in place of the TriangleStream, LineStream or PointStream it asks for (see
// the end of this file).
//
// For a shape, a vertex is put where the watch has it at the moment it is
// appended. Where the position is in a vertex is for the host to say, which
// it does by making the shader's vertex type one of these.
interface IGpuspyPlaced
{
    [mutating] void gpuspyPlace();
};

struct GpuspyCarried<T>
{
    T              gpuspy_user;
    GpuspyVaryings gpuspy_spy;
};

GpuspyCarried<T> gpuspyCarry<T : IGpuspyPlaced>(T vertex)
{
    T placed = vertex;
    placed.gpuspyPlace();
    GpuspyCarried<T> carried;
    carried.gpuspy_user = placed;
    carried.gpuspy_spy  = gpuspy_varyings;
    return carried;
}

struct GpuspyTriangleStream<T : IGpuspyPlaced>
{
    TriangleStream<GpuspyCarried<T> > inner;
    [mutating] void Append(T vertex) { inner.Append(gpuspyCarry(vertex)); }
    [mutating] void RestartStrip()   { inner.RestartStrip(); }
};

struct GpuspyLineStream<T : IGpuspyPlaced>
{
    LineStream<GpuspyCarried<T> > inner;
    [mutating] void Append(T vertex) { inner.Append(gpuspyCarry(vertex)); }
    [mutating] void RestartStrip()   { inner.RestartStrip(); }
};

struct GpuspyPointStream<T : IGpuspyPlaced>
{
    PointStream<GpuspyCarried<T> > inner;
    [mutating] void Append(T vertex) { inner.Append(gpuspyCarry(vertex)); }
    [mutating] void RestartStrip()   { inner.RestartStrip(); }
};

#endif // GPUSPY_GEOMETRY_STREAMS

#ifdef GPUSPY_MESH_WATCHES

// A mesh shader hands its watches on with its triangles: once it has run, the
// host's entry point gives every primitive what was watched. For that it has
// to know how many there are, which the shader says in SetMeshOutputCounts
// (see the end of this file).
static uint gpuspy_primitives;

void gpuspySetMeshOutputCounts(uint vertices, uint primitives)
{
    gpuspy_primitives = primitives;
    SetMeshOutputCounts(vertices, primitives);
}

#ifdef GPUSPY_MESH_VERTICES

// For a shape, a mesh shader says which of its vertices a position is of
// (WATCH_SHAPE_AT). Those of the shape that is being drawn are kept here, and
// the host's entry point moves the vertices to them once the shader has run.
static float4 gpuspy_placed[GPUSPY_MESH_VERTICES];
static bool   gpuspy_isPlaced[GPUSPY_MESH_VERTICES];

void gpuspyPlaceBegin()
{
    for (uint i = 0; i < GPUSPY_MESH_VERTICES; i++) gpuspy_isPlaced[i] = false;
}

#endif // GPUSPY_MESH_VERTICES

#endif // GPUSPY_MESH_WATCHES

#endif // GPUSPY_VERTEX_WATCHES

void gpuspyPlaceVertex(uint keyHash, uint vertex, uint components, float4 value)
{
#ifdef GPUSPY_MESH_VERTICES
    uint slot = gpuspyVertexSlotOf(keyHash);
    if (gpuspy_params.shape == 0 || slot + 1 != gpuspy_params.shape || vertex >= GPUSPY_MESH_VERTICES) return;
    gpuspy_placed[vertex]   = gpuspyShapePoint(components, value);
    gpuspy_isPlaced[vertex] = true;
#endif
}

void gpuspyStoreVertex(uint keyHash, uint meta, float4 value)
{
#ifdef GPUSPY_VERTEX_WATCHES
    uint slot = gpuspyVertexSlotOf(keyHash);
    if (slot >= GPUSPY_VERTEX_WATCHES) return;
    gpuspy_varyings.blended[slot] = value;
    gpuspy_varyings.first[slot] = value;
    gpuspy_varyings.meta[slot / 4][slot % 4] = meta;
#endif
}

void gpuspyStore(uint keyHash, uint kind, uint components, float4 value)
{
#ifdef GPUSPY_PROBE
    // Never run. It keeps the key in the compiled code of every stage that
    // reaches this watch, which is how the host tells where a watch is.
    gpuspy_meta[int3(0, 0, 0)] = keyHash;
#else
    uint meta = (kind << 8) | components;
    __stage_switch
    {
    case vertex:
        gpuspyStoreVertex(keyHash, meta, value);
    case domain:
        gpuspyStoreVertex(keyHash, meta, value);
    case geometry:
        gpuspyStoreVertex(keyHash, meta, value);
    case mesh:
        gpuspyStoreVertex(keyHash, meta, value);
    case fragment:
        gpuspyStoreLayer(gpuspyLayerOf(keyHash), meta, value);
    case compute:
        gpuspyStoreCell(gpuspyLayerOf(keyHash), meta, value);
    case raygen:
        gpuspyStoreRay(gpuspyLayerOf(keyHash), meta, value);
    case miss:
        gpuspyStoreRay(gpuspyLayerOf(keyHash), meta, value);
    case closesthit:
        gpuspyStoreRay(gpuspyLayerOf(keyHash), meta, value);
    case anyhit:
        gpuspyStoreRay(gpuspyLayerOf(keyHash), meta, value);
    }
#endif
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

// A position: watched like any value, and marked for the host as something
// the mesh can be drawn at.
void gpuspyWatchShape(uint k, float2 v) { gpuspyWatch(k, v); }
void gpuspyWatchShape(uint k, float3 v) { gpuspyWatch(k, v); }
void gpuspyWatchShape(uint k, float4 v) { gpuspyWatch(k, v); }

// The same from a mesh shader, which says which of its vertices it is of.
void gpuspyWatchShapeAt(uint k, uint vertex, float2 v) { gpuspyWatch(k, v); gpuspyPlaceVertex(k, vertex, 2, float4(v, 0, 0)); }
void gpuspyWatchShapeAt(uint k, uint vertex, float3 v) { gpuspyWatch(k, v); gpuspyPlaceVertex(k, vertex, 3, float4(v, 0)); }
void gpuspyWatchShapeAt(uint k, uint vertex, float4 v) { gpuspyWatch(k, v); gpuspyPlaceVertex(k, vertex, 4, v); }

void gpuspyTrigger(uint k, bool v) { gpuspyStore(k, kGpuspyTrigger, 1, float4(v ? 1.0 : 0.0, 0, 0, 0)); }

// Keys are strings of the form "<kind>|<line>|<name>". Slang hashes them at
// compile time and lists them in the reflection data, which is how the host
// learns what the shader watches.
#define GPUSPY_STR(s) #s
#define GPUSPY_KEY(kind, line, name) GPUSPY_STR(kind|line|name)

#define WATCH(x)          gpuspyWatch(getStringHash(GPUSPY_KEY(watch, __LINE__, x)), x)
#define WATCH_AS(name, x) gpuspyWatch(getStringHash(GPUSPY_KEY(named, __LINE__, name)), x)
#define CAPTURE_IF(cond)  gpuspyTrigger(getStringHash(GPUSPY_KEY(trigger, __LINE__, cond)), cond)
#define WATCH_SHAPE(x)          gpuspyWatchShape(getStringHash(GPUSPY_KEY(shape, __LINE__, x)), x)
#define WATCH_SHAPE_AS(name, x) gpuspyWatchShape(getStringHash(GPUSPY_KEY(shapenamed, __LINE__, name)), x)
#define WATCH_SHAPE_AT(vertex, x) \
    gpuspyWatchShapeAt(getStringHash(GPUSPY_KEY(shapeat, __LINE__, x)), vertex, x)
#define WATCH_SHAPE_AT_AS(vertex, name, x) \
    gpuspyWatchShapeAt(getStringHash(GPUSPY_KEY(shapeatnamed, __LINE__, name)), vertex, x)

#endif // GPUSPY
#endif // GPUSPY_SLANG

#ifdef GPUSPY_GEOMETRY_STREAMS
// From here on, which is the shader itself, a stream is one that carries the
// watches along. These come last so that nothing above is affected.
#define TriangleStream GpuspyTriangleStream
#define LineStream     GpuspyLineStream
#define PointStream    GpuspyPointStream
#endif

#ifdef GPUSPY_MESH_WATCHES
#define SetMeshOutputCounts gpuspySetMeshOutputCounts
#endif
