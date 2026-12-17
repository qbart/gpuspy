// Shaders that trace rays. A ray generation shader starts a ray for every
// pixel. What the ray does next runs a shader of its own: a closest hit
// shader for the nearest thing it hit, a miss shader when it hit nothing, an
// any hit shader that can let it pass through. A hit shader can trace more
// rays: a shadow ray here, and a mirrored one from the mirror ball.
//   gpuspy view examples/raytracing/raytracing.json

struct Camera
{
    float4x4 invViewProj;
    float3   position;
};

struct Light
{
    float3 direction; // towards the light
    float  time;
};

ConstantBuffer<Camera> camera;
ConstantBuffer<Light>  light;

// What the rays can hit: the project file lists the meshes, and which hit
// shaders run for each.
RaytracingAccelerationStructure world;

// The same meshes as lists a shader can read, for the normal at a hit: all
// their vertices, the corners of their triangles as places in that list, and
// where in the two each object starts.
struct WorldVertex
{
    float3 normal;
};

struct WorldObject
{
    uint firstIndex, indexCount, firstVertex, vertexCount;
};

StructuredBuffer<WorldVertex> worldVertices; // "world.vertices"
StructuredBuffer<uint>        worldIndices;  // "world.indices"
StructuredBuffer<WorldObject> worldObjects;  // "world.objects"

// The picture the pass leaves.
RWTexture2D<float4> picture;

// What a ray brings back.
struct Payload
{
    float3 colour;
    float  distance; // to what it hit; negative for a miss
    uint   depth;    // 0 for the ray from the camera, 1 for one traced from what that hit
};

struct Shadow
{
    bool lit;
};

static const uint kSkyMiss    = 0; // the miss shaders, in the order they are in this file
static const uint kShadowMiss = 1;

float3 skyColour(float3 direction)
{
    float up = saturate(direction.y * 0.5 + 0.5);
    return lerp(float3(0.75, 0.82, 0.9), float3(0.2, 0.42, 0.8), up);
}

[shader("raygeneration")]
void rayMain()
{
    uint2 pixel = DispatchRaysIndex().xy;
    float2 uv = (float2(pixel) + 0.5) / float2(DispatchRaysDimensions().xy);
    float4 far = mul(camera.invViewProj, float4(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, 1.0, 1.0));

    RayDesc ray;
    ray.Origin    = camera.position;
    ray.Direction = normalize(far.xyz / far.w - camera.position);
    ray.TMin      = 0.001;
    ray.TMax      = 1000.0;

    Payload payload = { float3(0.0), -1.0, 0 };
    TraceRay(world, RAY_FLAG_NONE, 0xff, 0, 0, kSkyMiss, ray, payload);

    // A watch here has a value for every pixel.
    WATCH_AS("distance", payload.distance);
    picture[pixel] = float4(payload.colour, 1.0);
}

[shader("miss")]
void skyMiss(inout Payload payload)
{
    payload.colour   = skyColour(WorldRayDirection());
    payload.distance = -1.0;
}

// For a ray towards the light: nothing in the way.
[shader("miss")]
void shadowMiss(inout Shadow shadow)
{
    shadow.lit = true;
}

// The normal where the ray hit: those of the triangle's corners, blended by
// how near the hit is to each, and turned towards where the ray came from.
float3 hitNormal(float2 near)
{
    WorldObject object = worldObjects[InstanceIndex()];
    uint   corner = object.firstIndex + PrimitiveIndex() * 3;
    float3 normal = worldVertices[worldIndices[corner]].normal * (1.0 - near.x - near.y) +
                    worldVertices[worldIndices[corner + 1]].normal * near.x +
                    worldVertices[worldIndices[corner + 2]].normal * near.y;
    normal = normalize(mul(ObjectToWorld3x4(), float4(normal, 0.0)));
    return dot(normal, WorldRayDirection()) > 0.0 ? -normal : normal;
}

bool lightReaches(float3 at, float3 normal)
{
    RayDesc ray;
    ray.Origin    = at + normal * 0.002;
    ray.Direction = normalize(light.direction);
    ray.TMin      = 0.0;
    ray.TMax      = 100.0;
    // Only whether anything is in the way matters: no closest hit shader.
    // The any hit shader still runs, so the holes let the light through.
    Shadow shadow = { false };
    TraceRay(world, RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff, 0, 0,
             kShadowMiss, ray, shadow);
    return shadow.lit;
}

float3 lit(float3 surface, float3 at, float3 normal)
{
    bool reached = lightReaches(at, normal);
    // A watch in a hit shader has a value where a ray from the camera, or a
    // mirrored one, hit an object this shader runs for.
    WATCH_AS("light reaches", reached);
    float towards = saturate(dot(normal, normalize(light.direction)));
    return surface * (0.18 + (reached ? 0.82 * towards : 0.0));
}

// The first closest hit shader is for every object that names none.
[shader("closesthit")]
void solidHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    float3 at     = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    float3 normal = hitNormal(attributes.barycentrics);
    uint   object = InstanceIndex();
    WATCH(object);

    float3 surface = object == 0 ? float3(0.62, 0.6, 0.56) : float3(0.85, 0.35, 0.2);
    if (object == 0)
    {
        // The floor is checkered.
        float2 tile = floor(at.xz);
        surface *= fmod(abs(tile.x + tile.y), 2.0) < 0.5 ? 1.0 : 0.72;
    }
    payload.colour   = lit(surface, at, normal);
    payload.distance = RayTCurrent();
}

// The mirror ball names this one with "hit".
[shader("closesthit")]
void mirrorHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    float3 at     = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    float3 normal = hitNormal(attributes.barycentrics);
    float  distance = RayTCurrent();
    uint   depth  = payload.depth;

    float3 seen = float3(0.0);
    if (depth == 0)
    {
        RayDesc ray;
        ray.Origin    = at + normal * 0.002;
        ray.Direction = reflect(WorldRayDirection(), normal);
        ray.TMin      = 0.0;
        ray.TMax      = 1000.0;
        Payload mirrored = { float3(0.0), -1.0, depth + 1 };
        TraceRay(world, RAY_FLAG_NONE, 0xff, 0, 0, kSkyMiss, ray, mirrored);
        seen = mirrored.colour;
        WATCH_AS("mirrored distance", mirrored.distance);
    }
    payload.colour   = seen * float3(0.9, 0.92, 0.95) + 0.03;
    payload.distance = distance;
}

// The cube names this one with "anyHit": it runs for every triangle of the
// cube a ray could hit, and can say that the ray did not.
[shader("anyhit")]
void holesAnyHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    // Round holes in each triangle, from where in the triangle the hit is.
    float2 cell = frac(attributes.barycentrics * 5.0) - 0.5;
    float  size = 0.3 + 0.12 * sin(light.time * 2.0);
    if (length(cell) < size) IgnoreHit();
}
