// Ray queries: a fragment shader that traces rays itself. Every pixel sends
// one into the scene, a second from what it hit towards the light, and a
// third off anything that mirrors.
//   gpuspy view examples/rays/rays.json
//
// What the rays can hit is listed in the project file; there is no mesh to
// draw but the triangle that covers the picture.

struct Camera
{
    float4x4 invViewProj; // from the picture back into the world
    float3   position;
};

struct Look
{
    float3 lightDirection; // towards the light
    float  mirror;         // how much of the mirrored colour the ground and the cube show
    float3 skyTop;
    float3 skyHorizon;
};

ConstantBuffer<Camera> camera;
ConstantBuffer<Look>   look;

// "world" in the project file: a list of meshes. A ray that hits one learns
// which by its place in that list.
RaytracingAccelerationStructure world;

// The same meshes as buffers, to look up what a ray hit: all their vertices
// one after the other ("world.vertices"; a field gets the mesh attribute it
// is named for), the corners of all their triangles as places in that list
// ("world.indices"), and where each mesh starts ("world.objects").
struct WorldVertex
{
    float3 normal;
};

struct WorldObject
{
    uint firstIndex, indexCount, firstVertex, vertexCount;
};

StructuredBuffer<WorldVertex> worldVertices;
StructuredBuffer<uint>        worldIndices;
StructuredBuffer<WorldObject> worldObjects;

static const uint kGround = 0;
static const uint kCube   = 3;

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float2 screen; // -1..1 across the picture
};

[shader("vertex")]
VertexOutput vertexMain(float3 position : POSITION)
{
    VertexOutput output;
    output.clipPosition = float4(position, 1.0);
    output.screen = position.xy;
    return output;
}

struct Hit
{
    bool   found;
    float  distance;
    float3 position;
    float3 normal; // of the surface, turned to face where the ray came from
    uint   object; // its place in the project file's list
};

Hit trace(float3 origin, float3 direction)
{
    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = direction;
    ray.TMin      = 0.001;
    ray.TMax      = 1000.0;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(world, RAY_FLAG_NONE, 0xff, ray);
    while (query.Proceed()) {}

    Hit hit;
    hit.found = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    if (!hit.found) return hit;

    hit.distance = query.CommittedRayT();
    hit.position = origin + direction * hit.distance;
    hit.object   = query.CommittedInstanceIndex();

    // The normal there: those of the triangle's three corners, blended by
    // how near the hit is to each, then turned the way the model turns the mesh.
    uint   corner = worldObjects[hit.object].firstIndex + query.CommittedPrimitiveIndex() * 3;
    float2 near   = query.CommittedTriangleBarycentrics();
    float3 normal = worldVertices[worldIndices[corner]].normal * (1.0 - near.x - near.y) +
                    worldVertices[worldIndices[corner + 1]].normal * near.x +
                    worldVertices[worldIndices[corner + 2]].normal * near.y;
    hit.normal = normalize(mul(query.CommittedObjectToWorld3x4(), float4(normal, 0.0)));
    if (dot(hit.normal, direction) > 0.0) hit.normal = -hit.normal;
    return hit;
}

// Whether anything stands between a point and the light. The first thing in
// the way settles it, so the ray stops there.
bool shadowed(float3 position, float3 normal)
{
    RayDesc ray;
    ray.Origin    = position + normal * 0.002;
    ray.Direction = normalize(look.lightDirection);
    ray.TMin      = 0.0;
    ray.TMax      = 1000.0;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(world, RAY_FLAG_NONE, 0xff, ray);
    while (query.Proceed()) {}
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float3 sky(float3 direction)
{
    return lerp(look.skyHorizon, look.skyTop, saturate(direction.y * 1.5));
}

float3 surface(Hit hit)
{
    if (hit.object == kGround) {
        float2 tile = floor(hit.position.xz);
        return fmod(abs(tile.x + tile.y), 2.0) < 0.5 ? float3(0.42, 0.43, 0.46) : float3(0.10, 0.11, 0.13);
    }
    if (hit.object == 1) return float3(0.80, 0.12, 0.08);
    if (hit.object == 2) return float3(0.90, 0.55, 0.06);
    return float3(0.06, 0.25, 0.70);
}

// The colour of what a ray hit, lit by the light and the sky.
float3 shade(Hit hit, out float lit)
{
    float facing = saturate(dot(hit.normal, normalize(look.lightDirection)));
    lit = facing > 0.0 && !shadowed(hit.position, hit.normal) ? facing : 0.0;
    float3 ambient = sky(hit.normal) * 0.2;
    return surface(hit) * (lit + ambient);
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    // The ray through this pixel: from the camera to where the pixel is on
    // the far plane.
    float4 far = mul(camera.invViewProj, float4(input.screen, 1.0, 1.0));
    float3 direction = normalize(far.xyz / far.w - camera.position);

    Hit hit = trace(camera.position, direction);
    float3 color = sky(direction);
    if (hit.found) {
        WATCH_AS("distance", hit.distance);
        WATCH_AS("object", hit.object);
        WATCH_AS("normal", hit.normal);

        float lit;
        color = shade(hit, lit);
        WATCH(lit);

        if (hit.object == kGround || hit.object == kCube) {
            // One bounce: what a mirror here would show.
            float3 bounced = reflect(direction, hit.normal);
            Hit mirrored = trace(hit.position + hit.normal * 0.002, bounced);
            float3 seen = sky(bounced);
            if (mirrored.found) {
                WATCH_AS("object in the mirror", mirrored.object);
                float mirroredLit;
                seen = shade(mirrored, mirroredLit);
            }
            // More of it at a grazing angle, as on anything polished.
            float grazing = pow(1.0 - saturate(dot(-direction, hit.normal)), 5.0);
            float amount = lerp(look.mirror, 1.0, grazing);
            WATCH_AS("mirror amount", amount);
            color = lerp(color, seen, amount);
        }
    }

    CAPTURE_IF(any(isnan(color)));
    return float4(color, 1.0);
}
