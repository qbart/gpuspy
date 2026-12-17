// Water on a flat plane. The vertex shader moves the plane's vertices with a
// few waves, which is why the plane is made of many segments; the fragment
// shader adds ripples from a texture and takes its colours from two gradients.
//   gpuspy view examples/water/water.json

struct Scene
{
    float4x4 viewProj;
    float4x4 model;
    float3   cameraPosition;
    float    time;
};

struct Water
{
    float  waveHeight;     // of the largest wave, from rest to crest
    float  waveLength;     // of the largest wave, crest to crest
    float  choppiness;     // 0: round swell, 1: sharp crests
    float  speed;          // 1: as fast as waves of that length travel
    float2 wind;           // where the waves go, along x and z
    float  rippleStrength;
    float  foam;           // 0: none, 1: on every crest
    float3 sunDirection;   // towards the sun
    float3 sunColour;
};

ConstantBuffer<Scene> scene;
ConstantBuffer<Water> water;

Sampler2D ripples;    // rgb: normal of the ripples, a: their height
Sampler2D waterRamp;  // from the colour of deep water to that of a crest
Sampler2D skyRamp;    // from the horizon to straight up

// Each wave: the angle it is turned from the wind, then its length and
// height as parts of the largest one's.
static const int kWaves = 5;
static const float3 kWave[kWaves] = {
    float3( 0.00, 1.00, 1.00),
    float3( 0.45, 0.62, 0.50),
    float3(-0.60, 0.41, 0.32),
    float3( 1.10, 0.23, 0.16),
    float3(-1.30, 0.14, 0.09),
};

struct Surface
{
    float3 offset; // from where the vertex rests
    float3 normal;
};

// Gerstner waves: a point of the surface goes round in a circle as a wave
// passes, which pulls the crests together and makes them sharp.
Surface waves(float2 at, float time)
{
    const float pi = 3.14159265;
    float2 wind = normalize(water.wind);
    Surface s;
    s.offset = 0;
    s.normal = float3(0, 1, 0);
    for (int i = 0; i < kWaves; i++)
    {
        float c = cos(kWave[i].x), sn = sin(kWave[i].x);
        float2 direction = float2(wind.x * c - wind.y * sn, wind.x * sn + wind.y * c);
        float k = 2.0 * pi / (water.waveLength * kWave[i].y);
        float height = water.waveHeight * kWave[i].z;
        // Sideways each wave moves as far as it can without the surface
        // folding over itself, times the choppiness.
        float sideways = water.choppiness / (k * kWaves);
        float phase = k * dot(direction, at) - sqrt(9.81 * k) * water.speed * time;

        s.offset.xz += direction * (sideways * cos(phase));
        s.offset.y  += height * sin(phase);
        s.normal.xz -= direction * (k * height * cos(phase));
        s.normal.y  -= k * sideways * sin(phase);
    }
    s.normal = normalize(s.normal);
    return s;
}

struct VertexInput
{
    float3 position;
    float2 uv;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 worldPosition;
    float3 normal;
    float2 uv;
    float  height;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    float3 rest = mul(scene.model, float4(input.position, 1.0)).xyz;
    Surface surface = waves(rest.xz, scene.time);

    // Watches in the vertex shader: what the waves do to each vertex.
    float height = surface.offset.y;
    WATCH(height);
    WATCH_AS("pulled sideways", surface.offset.xz);

    VertexOutput output;
    output.worldPosition = rest + surface.offset;
    output.clipPosition  = mul(scene.viewProj, float4(output.worldPosition, 1.0));
    output.normal        = surface.normal;
    output.uv            = input.uv;
    output.height        = height;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float3 toEye = scene.cameraPosition - input.worldPosition;
    float distance = length(toEye);
    toEye /= distance;

    // Two copies of the ripples drift over each other. On the plane u runs
    // along x and v along z, so that is where a ripple tilts the normal to.
    // Far away a ripple is smaller than a pixel and would only flicker.
    float2 drift = normalize(water.wind) * scene.time * 0.04;
    float4 near = ripples.Sample(input.uv - drift);
    float4 far  = ripples.Sample(input.uv * 0.37 - drift * 0.6 + 0.5);
    float2 tilt = (near.xy + far.xy - 1.0) * water.rippleStrength * saturate(12.0 / distance);
    float3 normal = normalize(normalize(input.normal) + float3(tilt.x, 0.0, tilt.y));
    WATCH(normal);

    // Seen from above water shows its own colour, at a flat angle the sky.
    float facing = saturate(dot(normal, toEye));
    float fresnel = 0.02 + 0.98 * pow(1.0 - facing, 5.0);
    WATCH(fresnel);

    float crest = saturate(input.height / max(water.waveHeight * 1.6, 1e-4) * 0.5 + 0.5);
    float3 body = waterRamp.Sample(float2(crest * 0.7 + facing * 0.3, 0.5)).rgb;

    float3 mirrored = reflect(-toEye, normal);
    float3 sky = skyRamp.Sample(float2(saturate(mirrored.y), 0.5)).rgb;
    float glint = pow(saturate(dot(mirrored, normalize(water.sunDirection))), 300.0);
    WATCH(glint);

    float foam = smoothstep(1.0 - water.foam * 0.5, 1.0, crest * 0.75 + (near.a + far.a) * 0.25);
    WATCH(foam);

    float3 color = lerp(body, sky, fresnel) + water.sunColour * glint * 4.0;
    color = lerp(color, float3(0.95, 0.97, 1.0), foam * 0.85);

    CAPTURE_IF(any(isnan(color)));
    return float4(color, 1.0);
}
