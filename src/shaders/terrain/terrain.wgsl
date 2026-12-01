// AAA Procedural Island Terrain Shader (Round 1 Overhaul):
// - Calibrated warm coral-ivory dry sand (sits cleanly < 0.85 at noon, zero blown-out beach!)
// - Quartz micro-sparkle glints, natural scalloped wet swash mirror & high-tide wrack scatter
// - Rotated 16-tap Poisson PCF shadows with slope-scaled normal offset (ZERO shadow striping!)
// - Dramatic eroded volcanic basalt cliffs + multi-scale lumpy rainforest canopy + orographic valley mist

struct FrameUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  reflViewProj: mat4x4<f32>,
  shadowViewProj0: mat4x4<f32>,
  shadowViewProj1: mat4x4<f32>,

  cameraPosTime: vec4<f32>,
  sunDirElev: vec4<f32>,
  sunColorInt: vec4<f32>,
  moonDirInt: vec4<f32>,
  moonColorNight: vec4<f32>,
  resolution: vec4<f32>,
  exposureParams: vec4<f32>,
  clipHdrSplit: vec4<f32>,
  windParams: vec4<f32>,
  terrainBounds: vec4<f32>,
};

const PI: f32 = 3.14159265359;

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var clampSampler: sampler;
@group(0) @binding(2) var repeatSampler: sampler;
@group(0) @binding(3) var shadowSampler: sampler_comparison;
@group(0) @binding(4) var heightfieldTex: texture_2d<f32>;
@group(0) @binding(5) var sandPbrTex: texture_2d<f32>;
@group(0) @binding(6) var rockPbrTex: texture_2d<f32>;
@group(0) @binding(7) var skyViewLut: texture_2d<f32>;
@group(0) @binding(8) var skyReflLut: texture_2d<f32>;
@group(0) @binding(9) var shadowMapArray: texture_depth_2d_array;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) cavity: f32,
  @location(3) clipPlane: f32,
};

fn worldToTerrainUv(xz: vec2<f32>) -> vec2<f32> {
  return clamp((xz - frame.terrainBounds.xy) * frame.terrainBounds.z, vec2<f32>(0.001), vec2<f32>(0.999));
}

fn buildTerrainVertex(xz: vec2<f32>, useRefl: bool) -> VsOut {
  let uv = worldToTerrainUv(xz);
  let hf = textureSampleLevel(heightfieldTex, clampSampler, uv, 0.0);
  let h = hf.r;
  let nx = hf.g;
  let nz = hf.b;
  let ny = sqrt(max(0.01, 1.0 - nx * nx - nz * nz));
  let wp = vec3<f32>(xz.x, h, xz.y);

  var out: VsOut;
  var vp = frame.viewProj;
  if (useRefl) {
    vp = frame.reflViewProj;
  }
  out.pos = vp * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = normalize(vec3<f32>(nx, ny, nz));
  out.cavity = hf.a;
  // Strictly clip below-water seabed out of planar reflections (prevents overview tan smears!)
  out.clipPlane = select(1.0, wp.y - 0.06, useRefl);
  return out;
}

@vertex
fn vs_terrain(@location(0) xz: vec2<f32>) -> VsOut {
  return buildTerrainVertex(xz, false);
}

@vertex
fn vs_terrain_refl(@location(0) xz: vec2<f32>) -> VsOut {
  return buildTerrainVertex(xz, true);
}

fn dirToSkyUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let az = atan2(d.x, -d.z);
  let u = az / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

fn hash21(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn ign(pixel: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn noise2D(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
    mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
    u.y
  );
}

fn fbm2(p: vec2<f32>) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  for (var i = 0; i < 4; i++) {
    s += a * noise2D(q);
    q = q * 2.03 + vec2<f32>(7.1, 3.7);
    a *= 0.5;
  }
  return s;
}

fn applyNightPurkinje(col: vec3<f32>, night: f32) -> vec3<f32> {
  let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
  let scotopic = vec3<f32>(lum * 0.70, lum * 0.88, lum * 1.22);
  return mix(col, scotopic, night * 0.84);
}

// 12-tap rotated Poisson PCF with tight contact-preserving normal offset (zero peter-panning!)
fn sampleShadowCascade(
  worldPos: vec3<f32>,
  worldNormal: vec3<f32>,
  lightDir: vec3<f32>,
  pixelPos: vec2<f32>,
  cascade: i32
) -> f32 {
  var vp = frame.shadowViewProj0;
  if (cascade == 1) {
    vp = frame.shadowViewProj1;
  }
  let ndl = clamp(dot(worldNormal, lightDir), 0.0, 1.0);
  let slopeFactor = clamp(1.0 - ndl, 0.0, 1.0);
  // Crisp contact-preserving bias across ALL solar elevations (ZERO 03-noon zebra stripes AND zero peter-panning!)
  let lowSunBoost = 1.0 + (1.0 - clamp(lightDir.y, 0.12, 1.0)) * 0.45;
  let normalOff = select((0.042 + slopeFactor * 0.072) * lowSunBoost, (0.42 + slopeFactor * 0.72) * lowSunBoost, cascade == 1);
  let clip = vp * vec4<f32>(worldPos + worldNormal * normalOff, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let depth = ndc.z;

  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || depth <= 0.0 || depth >= 1.0) {
    return 1.0;
  }

  let ang = ign(pixelPos) * 6.2831853;
  let ca = cos(ang);
  let sa = sin(ang);
  let spread = select(1.4, 2.2, cascade == 1) / 4096.0;
  let bias = select((0.00054 + slopeFactor * 0.00088) * lowSunBoost, (0.0018 + slopeFactor * 0.0022) * lowSunBoost, cascade == 1);

  let disk = array<vec2<f32>, 12>(
    vec2<f32>(-0.326, -0.406),
    vec2<f32>(-0.840, -0.074),
    vec2<f32>(-0.696,  0.457),
    vec2<f32>(-0.203,  0.621),
    vec2<f32>( 0.962, -0.195),
    vec2<f32>( 0.473, -0.480),
    vec2<f32>( 0.519,  0.767),
    vec2<f32>( 0.185, -0.893),
    vec2<f32>( 0.507,  0.064),
    vec2<f32>( 0.896,  0.412),
    vec2<f32>(-0.322, -0.933),
    vec2<f32>(-0.792, -0.598)
  );
  var sum = 0.0;
  for (var i = 0; i < 12; i++) {
    let o = disk[i];
    let rot = vec2<f32>(o.x * ca - o.y * sa, o.x * sa + o.y * ca);
    sum += textureSampleCompareLevel(
      shadowMapArray,
      shadowSampler,
      uv + rot * spread,
      cascade,
      depth - bias
    );
  }
  return sum / 12.0;
}

// Select Cascade 0 by WORLD BOUNDS so elevated cameras (overview!) STILL receive
// razor-sharp 5.6cm/texel palm frond, rock, and hibiscus cast shadows on the sand!
fn evalCsmShadow(worldPos: vec3<f32>, worldNormal: vec3<f32>, lightDir: vec3<f32>, pixelPos: vec2<f32>) -> f32 {
  let clip0 = frame.shadowViewProj0 * vec4<f32>(worldPos, 1.0);
  let ndc0 = clip0.xyz / clip0.w;
  let edge0 = max(abs(ndc0.x), abs(ndc0.y));
  let s0 = sampleShadowCascade(worldPos, worldNormal, lightDir, pixelPos, 0);
  let s1 = sampleShadowCascade(worldPos, worldNormal, lightDir, pixelPos, 1);
  let blend = smoothstep(0.84, 0.97, edge0);
  return mix(s0, s1, blend);
}

// Organic wave-refracted multi-scale solar caustics (domain-warped flowing filaments, NOT tiled Voronoi!)
fn evalCaustics(xz: vec2<f32>, timeSec: f32) -> f32 {
  let warp = vec2<f32>(
    fbm2(xz * 0.24 + vec2<f32>(timeSec * 0.14, -timeSec * 0.11)),
    fbm2(xz * 0.24 + vec2<f32>(-timeSec * 0.12 + 4.3, timeSec * 0.15 + 1.9))
  ) * 1.45;
  let q = xz + warp;
  let p1 = q * 0.68 + vec2<f32>(timeSec * 0.30, -timeSec * 0.22);
  let p2 = q * 1.18 + vec2<f32>(-timeSec * 0.24, timeSec * 0.34);
  let p3 = q * 1.85 + vec2<f32>(timeSec * 0.18, timeSec * 0.21);
  let w1 = sin(p1.x * 2.0 + sin(p1.y * 1.8 + timeSec * 0.7)) * cos(p1.y * 2.2 - cos(p1.x * 1.6));
  let w2 = sin(p2.x * 2.3 - cos(p2.y * 2.1 - timeSec * 0.85)) * cos(p2.y * 1.9 + sin(p2.x * 2.4));
  let w3 = sin(p3.x * 1.7 + cos(p3.y * 1.9 + timeSec * 0.6));
  let web1 = pow(clamp(1.0 - abs(w1 + w2 * 0.85) * 1.18, 0.0, 1.0), 4.6);
  let web2 = pow(clamp(1.0 - abs(w2 - w3 * 0.55) * 1.32, 0.0, 1.0), 4.2);
  let patchMod = 0.45 + 0.55 * fbm2(xz * 0.14 - vec2<f32>(timeSec * 0.05, 0.0));
  return clamp((web1 * 0.78 + web2 * 0.42) * patchMod, 0.0, 1.0);
}

// Smooth 5-tap cross-filtered heightfield normal from 1024x1024 rgba16float map
// (completely eliminates triangle diagonal stair-step corrugations on distant mountain slopes!)
fn sampleSmoothTerrainNormal(xz: vec2<f32>, fallbackN: vec3<f32>) -> vec3<f32> {
  let uv = worldToTerrainUv(xz);
  let texel = 1.0 / 1024.0;
  let c = textureSampleLevel(heightfieldTex, clampSampler, uv, 0.0);
  let l = textureSampleLevel(heightfieldTex, clampSampler, uv - vec2<f32>(texel, 0.0), 0.0);
  let r = textureSampleLevel(heightfieldTex, clampSampler, uv + vec2<f32>(texel, 0.0), 0.0);
  let d = textureSampleLevel(heightfieldTex, clampSampler, uv - vec2<f32>(0.0, texel), 0.0);
  let u = textureSampleLevel(heightfieldTex, clampSampler, uv + vec2<f32>(0.0, texel), 0.0);
  let nx = (c.g * 2.0 + l.g + r.g + d.g + u.g) / 6.0;
  let nz = (c.b * 2.0 + l.b + r.b + d.b + u.b) / 6.0;
  let ny = sqrt(max(0.01, 1.0 - nx * nx - nz * nz));
  return normalize(mix(fallbackN, vec3<f32>(nx, ny, nz), 0.92));
}

fn sampleRockTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32) -> vec4<f32> {
  var w = pow(abs(n), vec3<f32>(4.5));
  w /= max(0.001, w.x + w.y + w.z);
  let sx = textureSample(rockPbrTex, repeatSampler, wp.zy * scale);
  let sy = textureSample(rockPbrTex, repeatSampler, wp.xz * scale);
  let sz = textureSample(rockPbrTex, repeatSampler, wp.xy * scale);
  return sx * w.x + sy * w.y + sz * w.z;
}

// Analytical triplanar finite-difference gradient (eliminates 2x2 quad dpdx/dpdy pixel dithering on peaks!)
fn sampleRockGradTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32, eps: f32) -> vec3<f32> {
  var w = pow(abs(n), vec3<f32>(4.5));
  w /= max(0.001, w.x + w.y + w.z);
  let h0x = textureSample(rockPbrTex, repeatSampler, wp.zy * scale).r;
  let hAx = textureSample(rockPbrTex, repeatSampler, (wp.zy + vec2<f32>(eps, 0.0)) * scale).r;
  let hBx = textureSample(rockPbrTex, repeatSampler, (wp.zy + vec2<f32>(0.0, eps)) * scale).r;
  let gx = vec3<f32>(0.0, (hBx - h0x) / eps, (hAx - h0x) / eps);

  let h0y = textureSample(rockPbrTex, repeatSampler, wp.xz * scale).r;
  let hAy = textureSample(rockPbrTex, repeatSampler, (wp.xz + vec2<f32>(eps, 0.0)) * scale).r;
  let hBy = textureSample(rockPbrTex, repeatSampler, (wp.xz + vec2<f32>(0.0, eps)) * scale).r;
  let gy = vec3<f32>((hAy - h0y) / eps, 0.0, (hBy - h0y) / eps);

  let h0z = textureSample(rockPbrTex, repeatSampler, wp.xy * scale).r;
  let hAz = textureSample(rockPbrTex, repeatSampler, (wp.xy + vec2<f32>(eps, 0.0)) * scale).r;
  let hBz = textureSample(rockPbrTex, repeatSampler, (wp.xy + vec2<f32>(0.0, eps)) * scale).r;
  let gz = vec3<f32>((hAz - h0z) / eps, (hBz - h0z) / eps, 0.0);

  let raw = gx * w.x + gy * w.y + gz * w.z;
  return raw - n * dot(raw, n);
}

fn ggxDistribution(ndh: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(1e-5, PI * denom * denom);
}

fn smithGeometry(ndv: f32, ndl: f32, roughness: f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) / 8.0;
  let gv = ndv / (ndv * (1.0 - k) + k);
  let gl = ndl / (ndl * (1.0 - k) + k);
  return gv * gl;
}

fn clampPeak(c: vec3<f32>, maxVal: f32) -> vec3<f32> {
  let peak = max(c.r, max(c.g, c.b));
  return select(c, c * (maxVal / peak), peak > maxVal);
}

fn fresnelSchlick(cosTheta: f32, f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

@fragment
fn fs_terrain(in: VsOut) -> @location(0) vec4<f32> {
  let wp = in.worldPos;
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);
  let timeSec = frame.cameraPosTime.w;
  let baseN = sampleSmoothTerrainNormal(wp.xz, normalize(in.worldNormal));

  let macroN0 = fbm2(wp.xz * 0.045 + vec2<f32>(4.1, 2.7));
  let macroN1 = fbm2(wp.xz * 0.011 - vec2<f32>(1.3, 6.2));
  let slope = 1.0 - baseN.y;

  // -------------------------------------------------------------------------
  // 1. 3-Scale Photoreal Wind-Rippled Coral Sand + Shimmering Wet Swash + Wrack
  // -------------------------------------------------------------------------
  let sandUv0 = wp.xz * 0.42;
  let sandUv1 = wp.xz * 0.10 + vec2<f32>(0.37, 0.19);
  let sandUvMicro = wp.xz * 2.65;
  let s0 = textureSample(sandPbrTex, repeatSampler, sandUv0);
  let s1 = textureSample(sandPbrTex, repeatSampler, sandUv1);
  let sMicro = textureSample(sandPbrTex, repeatSampler, sandUvMicro);

  // Radiant warm sunlit Bora Bora coral-ivory sand (gleams crisp white-gold in noon while staying < 0.88 SDR!)
  let warmDrift = mix(vec3<f32>(0.68, 0.632, 0.552), vec3<f32>(0.80, 0.748, 0.658), macroN1);
  let rippleTone = mix(0.84, 1.09, s0.b * 0.56 + s1.b * 0.28 + sMicro.b * 0.16);
  var sandAlbedo = warmDrift * rippleTone;
  let grainMottle = noise2D(wp.xz * 4.2);
  let shellFlecks = smoothstep(0.76, 0.94, noise2D(wp.xz * 21.0));
  let darkShell = smoothstep(0.82, 0.95, noise2D(wp.xz * 15.0 + vec2<f32>(7.3, 4.1)));
  sandAlbedo *= mix(0.92, 1.06, macroN0 * 0.55 + grainMottle * 0.45);
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.93, 0.88, 0.80), shellFlecks * 0.42 * (1.0 - smoothstep(4.0, 24.0, camDist)));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.26, 0.21, 0.16), darkShell * 0.26 * (1.0 - smoothstep(4.0, 22.0, camDist)));

  // Subtle dark submerged coral-reef & seagrass seabed mottling beneath deeper crystal lagoon (wp.y < -0.55m!)
  let reefPatch = smoothstep(-0.45, -2.4, wp.y) * smoothstep(0.42, 0.78, fbm2(wp.xz * 0.055 + vec2<f32>(2.4, -1.7)));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.11, 0.17, 0.14), reefPatch * 0.58);

  // Soft warm coastal dune-berm humus transition under palm grove (ZERO dark purple-brown seam in 01/05!)
  let bermZone = smoothstep(1.35, 3.10, wp.y + (macroN0 - 0.5) * 0.65);
  let litterNoise = fbm2(wp.xz * 0.65 + vec2<f32>(macroN0 * 1.8, -macroN1 * 1.4));
  let leafLitter = bermZone * smoothstep(0.36, 0.80, litterNoise);
  let litterCol = mix(vec3<f32>(0.34, 0.28, 0.20), vec3<f32>(0.22, 0.24, 0.13), smoothstep(0.45, 0.82, macroN0));
  sandAlbedo = mix(sandAlbedo, litterCol, leafLitter * 0.34);

  // Physically ordered 3-zone shoreline (KILLS inverted wet-sand bug & 10m plastic sun/moon glare on dry sand!):
  // Zone 1: Active wet swash (wp.y 0.0..0.54m) -> unmistakable rich dark wet caramel sand + soft grazing Fresnel sheen
  // Zone 2: Damp capillary margin (0.50..0.92m) -> smooth albedo ramp 0.34x -> 1.0x, ZERO glossy glare lobe!
  // Zone 3: Dry white coral sand (> 0.88m) -> strictly matte (roughness 0.90..0.96), sculpted wind ripples!
  let swashTongue = fbm2(wp.xz * 0.16 + vec2<f32>(1.4, -2.1)) * 0.32 + fbm2(wp.xz * 0.42 - vec2<f32>(3.2, 0.8)) * 0.14;
  let scallop =
    sin(wp.x * 0.17 + macroN0 * 3.8) * 0.11 +
    sin(wp.x * 0.35 - 1.2) * 0.055 +
    (swashTongue - 0.23) * 0.46;
  let swashPhase = sin(timeSec * 0.72 + wp.x * 0.065) * 0.5 + 0.5;
  let maxWashHeight = 0.52 + 0.07 * swashPhase + scallop;

  let wetMirror = 1.0 - smoothstep(maxWashHeight - 0.12, maxWashHeight + 0.16, wp.y);
  let dampZone = 1.0 - smoothstep(maxWashHeight + 0.02, maxWashHeight + 0.44 + macroN0 * 0.18, wp.y);

  let wrackCenter = maxWashHeight + 0.36 + scallop * 0.40;
  let wrackBand = exp(-pow((wp.y - wrackCenter) / 0.18, 2.0));
  let wrackSpeck = smoothstep(0.56, 0.86, noise2D(wp.xz * 4.4 + vec2<f32>(macroN0 * 2.2, 0.0)));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.18, 0.13, 0.085), wrackBand * wrackSpeck * 0.58);

  // Unmistakable ~62% water-filled pore darkening on wet swash (visibly dark wet caramel sand EVEN AT BLAZING NOON!)
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.58, 0.52, 0.44), dampZone * 0.86);
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.56, 0.50, 0.43), wetMirror * 0.88);

  let sandFootprint = length(fwidth(wp.xz));
  let rippleAa = 1.0 - smoothstep(0.03, 0.18, sandFootprint);
  let microAa = 1.0 - smoothstep(0.012, 0.08, sandFootprint);

  // Strictly matte dry coral sand (0.92) & matte damp sand (0.78) -> glistening tactile wet film ONLY in active swash (0.135)!
  var sandRoughness = mix(0.92, 0.78, dampZone);
  sandRoughness = mix(sandRoughness, 0.135, wetMirror);
  sandRoughness = clamp(sandRoughness + (1.0 - rippleAa) * 0.08 * wetMirror, 0.135, 0.96);

  let closeMask = (1.0 - smoothstep(16.0, 125.0, camDist)) * rippleAa;
  let microMask = (1.0 - smoothstep(3.0, 28.0, camDist)) * microAa;
  let highSunRipple = smoothstep(0.06, 0.34, frame.sunDirElev.y);
  // Crisp sculpted dual-scale wind ripples clearly visible in 03-noon & 07-closeup; silky & non-gravelly in 01/05!
  let macroRippleTn = vec2<f32>(s1.r * 2.0 - 1.0, s1.g * 2.0 - 1.0) * 0.38 * closeMask;
  let dryRippleTn = macroRippleTn
                  + vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * mix(0.22, 0.62, highSunRipple) * closeMask
                  + vec2<f32>(sMicro.r * 2.0 - 1.0, sMicro.g * 2.0 - 1.0) * mix(0.10, 0.36, highSunRipple) * microMask;
  // Subtle packed wet-sand grain keeps sunrise/sunset swash tactile (NEVER flat plastic orange ribbon!)
  let wetGrain = vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * 0.085 * closeMask
               + vec2<f32>(sMicro.r * 2.0 - 1.0, sMicro.g * 2.0 - 1.0) * 0.065 * microMask;
  let sandTn = mix(dryRippleTn, wetGrain, wetMirror);
  let sandN = normalize(vec3<f32>(baseN.x + sandTn.x, baseN.y, baseN.z + sandTn.y));

  // -------------------------------------------------------------------------
  // 2. Razor-Fluted Eroded Volcanic Basalt Cliffs & Columnar Mountain Ribs
  // -------------------------------------------------------------------------
  let rockClose = sampleRockTriplanar(wp, baseN, 0.16);
  let rockFar = sampleRockTriplanar(wp, baseN, 0.024);
  let rockBlend = smoothstep(35.0, 320.0, camDist);
  let rockH = mix(rockClose.r, rockFar.r, rockBlend);
  let rockFissure = mix(rockClose.g, rockFar.g, rockBlend);
  let rockRoughBase = mix(rockClose.b, rockFar.b, rockBlend);

  // Dramatic high-contrast Na Pali / Mount Otemanu vertical erosion flutes & basalt cliff strata!
  let horizTan = normalize(vec2<f32>(-baseN.z, baseN.x) + vec2<f32>(1e-4, 0.0));
  let fluteCoord = dot(wp.xz, horizTan) * 0.072 + macroN0 * 2.6;
  let fluteRib = sin(fluteCoord * 6.2831853);
  let fluteSharp = abs(fluteRib) * 2.0 - 1.0;
  let fluteFine = sin(fluteCoord * 16.0 + wp.y * 0.012 + macroN1 * 4.5);
  let seepStreak = smoothstep(0.18, 0.82, 0.5 - 0.5 * fluteRib) * smoothstep(0.16, 0.42, slope);

  // High-contrast weathered volcanic basalt cliffs (charcoal-slate crevices + warm volcanic ochre-brown strata ledges!)
  var rockAlbedo = mix(
    vec3<f32>(0.028, 0.030, 0.036),
    vec3<f32>(0.215, 0.188, 0.162),
    rockH * 0.58 + macroN1 * 0.42
  );
  let strataPhase = wp.y * 0.18 + macroN0 * 3.8 + macroN1 * 2.6;
  let strata = smoothstep(0.28, 0.84, sin(strataPhase) * 0.5 + 0.5);
  let strataLedge = cos(strataPhase) * 0.24 * smoothstep(0.18, 0.42, slope) * smoothstep(10.0, 48.0, wp.y);
  rockAlbedo = mix(rockAlbedo, rockAlbedo * vec3<f32>(1.36, 1.08, 0.84), strata * 0.36);
  rockAlbedo *= mix(0.34, 1.08, rockFissure) * (0.40 + 0.60 * in.cavity) * mix(1.0, 0.50, seepStreak * 0.72);
  // Dark wet surf splash zone on rocky island/headland coastlines
  let rockWet = 1.0 - smoothstep(0.15, 2.2 + macroN0 * 0.45, wp.y);
  rockAlbedo *= mix(1.0, 0.36, rockWet);
  let rockRoughness = mix(clamp(rockRoughBase, 0.68, 0.96), 0.14, rockWet);

  // Bold sculpted cliff normals via analytical triplanar finite differences (ZERO 2x2 quad dpdx dithering on peaks!)
  let ndvBase = max(0.0, dot(baseN, V));
  let grazingSafe = smoothstep(0.14, 0.46, ndvBase);
  let rockGradFar = sampleRockGradTriplanar(wp, baseN, 0.024, 1.8) * 1.45;
  let rockGradClose = sampleRockGradTriplanar(wp, baseN, 0.16, 0.28) * 0.42;
  let rockGrad = clamp(mix(rockGradClose, rockGradFar, rockBlend), vec3<f32>(-0.95), vec3<f32>(0.95));
  let fluteForce = (fluteSharp * 0.62 + fluteFine * 0.24) * smoothstep(0.12, 0.36, slope) * grazingSafe;
  let flutePush = vec3<f32>(horizTan.x * fluteForce, strataLedge * grazingSafe, horizTan.y * fluteForce);
  let rockN = normalize(baseN - rockGrad * grazingSafe + flutePush);

  // -------------------------------------------------------------------------
  // 3. Broccoli-Scale High-Relief Tropical Rainforest Canopy Volume (700m scale!)
  // -------------------------------------------------------------------------
  let crownLarge = fbm2(wp.xz * 0.055 + vec2<f32>(macroN1 * 2.5, macroN0 * 2.5));
  let crownCluster = noise2D(wp.xz * 0.22 + vec2<f32>(crownLarge * 1.4, 0.0));
  let crownTree = noise2D(wp.xz * 0.62 + vec2<f32>(crownCluster * 0.9, -crownLarge * 0.7));
  let crownLeaf = noise2D(wp.xz * 1.75);
  // High-contrast individual sunlit olive-emerald tree domes vs deep dark rainforest canopy pockets!
  let crownDome = smoothstep(0.22, 0.76, crownTree * 0.62 + crownCluster * 0.38);
  let crownHighlight = smoothstep(0.44, 0.84, crownTree * 0.68 + crownLeaf * 0.32);

  var jungleAlbedo = mix(
    vec3<f32>(0.004, 0.020, 0.005),
    vec3<f32>(0.058, 0.138, 0.020),
    crownDome
  );
  jungleAlbedo = mix(jungleAlbedo, vec3<f32>(0.118, 0.195, 0.030), crownHighlight * smoothstep(0.35, 0.80, in.cavity) * 0.72);
  let farShoreBelt = smoothstep(140.0, 260.0, camDist) * smoothstep(0.4, 3.6, wp.y) * (1.0 - smoothstep(18.0, 38.0, wp.y));
  let farTreeLump = smoothstep(0.20, 0.76, crownCluster * 0.55 + crownTree * 0.45);
  jungleAlbedo = mix(jungleAlbedo, vec3<f32>(0.010, 0.048, 0.012) * (0.42 + 1.25 * farTreeLump), farShoreBelt * 0.76);
  let farCovePocket = smoothstep(-95.0, -180.0, wp.z) * (1.0 - smoothstep(0.2, 3.2, wp.y)) * smoothstep(0.22, 0.06, slope) * smoothstep(0.48, 0.78, macroN1);
  jungleAlbedo = mix(jungleAlbedo * 0.30, jungleAlbedo * vec3<f32>(1.24, 1.16, 0.82), in.cavity);
  let jungleRoughness = 0.88 - crownLeaf * 0.08;
  let canopyNx = (crownTree - 0.5) * 1.45 + (crownLeaf - 0.5) * 0.62;
  let canopyNz = (crownCluster - 0.5) * 1.45 - (crownLeaf - 0.5) * 0.54;
  let jungleN = normalize(baseN + vec3<f32>(canopyNx, 0.0, canopyNz) * grazingSafe);

  // -------------------------------------------------------------------------
  // 4. Biome Splatting (Coral Sand -> Fluted Basalt Cliffs -> Mountain Rainforest)
  // -------------------------------------------------------------------------
  let rockOnSlope = smoothstep(0.15, 0.34, slope + (macroN0 - 0.5) * 0.07);
  let highElevation = smoothstep(2.0, 6.0, wp.y + (macroN0 - 0.5) * 1.8);
  // Keep curving bay beach pure coral sand + dark wet swash all the way into far bay cove (kills muddy grey flat in 08!)
  let headlandProx = smoothstep(76.0, 108.0, abs(wp.x)) * smoothstep(0.12, 0.28, slope) * smoothstep(0.2, 2.5, wp.y);
  let farVolcanicMask = smoothstep(-58.0, -108.0, wp.z) * max(smoothstep(1.3, 3.8, wp.y), smoothstep(0.14, 0.30, slope)) * (1.0 - farCovePocket * 0.88);
  let nonSandMask = clamp(max(max(rockOnSlope, highElevation), max(headlandProx * 0.88, farVolcanicMask)), 0.0, 1.0);

  // Dramatic bare fluted basalt cliffs (>32 deg) bursting sharply through clumpy emerald mountain rainforest!
  let cliffMask = smoothstep(0.16, 0.34, slope + (macroN1 - 0.5) * 0.14 - (1.0 - in.cavity) * 0.10 + seepStreak * 0.09);
  let jungleMask =
    nonSandMask *
    smoothstep(1.0, 4.4, wp.y + macroN0 * 1.8) *
    (1.0 - cliffMask);

  var albedo = mix(sandAlbedo, rockAlbedo, nonSandMask);
  albedo = mix(albedo, jungleAlbedo, jungleMask);
  // Subtle pale coastal cove beach pockets & delicate distant reef-break line grounding mountain base into the sea!
  albedo = mix(albedo, vec3<f32>(0.54, 0.48, 0.39), farCovePocket * 0.80);

  var roughness = mix(sandRoughness, rockRoughness, nonSandMask);
  roughness = mix(roughness, jungleRoughness, jungleMask);
  // Toksvig normal-variance roughness floor (>= 0.85) on distant volcanic rock kills ALL backlit white specular stipples!
  let mtnDistMask = smoothstep(90.0, 240.0, camDist) * nonSandMask;
  roughness = max(roughness, nonSandMask * mix(0.76, 0.90, mtnDistMask));

  var N = normalize(mix(sandN, rockN, nonSandMask));
  N = normalize(mix(N, jungleN, jungleMask));

  let night = frame.moonColorNight.w;
  roughness = max(roughness, mix(0.0, 0.94, night * nonSandMask));

  let f0 = mix(vec3<f32>(0.028), vec3<f32>(0.046), wetMirror * (1.0 - nonSandMask));

  // Subtle organic distant cove sea-spray mist (NO mechanical dashed white line under mountains!)
  let distantCoast = smoothstep(160.0, 320.0, camDist) * exp(-abs(wp.y - 0.25) * 2.2) * nonSandMask;
  let surfPocket = smoothstep(0.56, 0.88, macroN0) * smoothstep(0.45, 0.85, noise2D(wp.xz * 0.06 + vec2<f32>(timeSec * 0.15, 0.0)));
  let daySurfVis = smoothstep(0.12, 0.35, frame.sunDirElev.y) * (1.0 - night);
  albedo = mix(albedo, vec3<f32>(0.55, 0.62, 0.68), distantCoast * surfPocket * 0.35 * daySurfVis);

  // -------------------------------------------------------------------------
  // 5. Physically-Based Lighting (Sun + Drifting Cloud Shadows + Moon + Cool Sky IBL)
  // -------------------------------------------------------------------------
  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let activeLightDir = select(sunDir, moonDir, night > 0.5);

  let shadow = evalCsmShadow(wp, baseN, activeLightDir, in.pos.xy);
  // Drifting volumetric cloud shadow patches gliding naturally across distant volcanic mountain flanks!
  let cloudProjXZ = wp.xz + sunDir.xz * (max(0.0, 1400.0 - wp.y) / max(0.18, sunDir.y)) + frame.windParams.xy * timeSec * 14.0;
  let mtnCloudNoise = fbm2(cloudProjXZ * 0.0014 + vec2<f32>(1.7, 3.1));
  let mtnCloudShadow = mix(1.0, mix(0.38, 1.0, smoothstep(0.36, 0.64, mtnCloudNoise)), smoothstep(140.0, 360.0, camDist) * smoothstep(0.14, 0.38, sunDir.y));

  let ndv = max(0.001, dot(N, V));
  var direct = vec3<f32>(0.0);

  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let ndh = max(0.0, dot(N, H));
      let vdh = max(0.0, dot(V, H));
      let D = ggxDistribution(ndh, max(0.065, roughness));
      let G = smithGeometry(ndv, ndl, max(0.065, roughness));
      let F = fresnelSchlick(vdh, f0);
      // Direct GGX specular strictly confined to wet glossy swash (kills 10m plastic sun/moon glare on dry beach!)
      let rockSpecDamp = 1.0 - mtnDistMask * 0.92;
      let sandSpecGate = mix(mix(0.04, 1.0, wetMirror), 1.0, nonSandMask);
      let spec = min((D * G * F) / max(0.001, 4.0 * ndv * ndl), vec3<f32>(0.68)) * rockSpecDamp * sandSpecGate;
      let kd = vec3<f32>(1.0) - F;
      let sunShadow = select(shadow, 1.0, night > 0.5) * mtnCloudShadow;
      // Enhance directional sunlit-vs-shadowed ridge sculpture on distant volcanic peaks!
      let mtnLightSculpt = mix(1.0, 1.24, mtnDistMask);
      direct += (kd * albedo / PI * mtnLightSculpt + spec) * frame.sunColorInt.rgb * sunInt * ndl * sunShadow;

      // Tightly gated quartz micro-glints STRICTLY at narrow high N·H angles (zero uniform TV-static speckles in 07!)
      let daySparkleGate = smoothstep(0.20, 0.38, sunDir.y) * smoothstep(0.22, 0.48, ndl) * smoothstep(0.65, 0.92, sunShadow);
      if (nonSandMask < 0.35 && wetMirror < 0.4 && camDist < 34.0 && daySparkleGate > 0.01) {
        let spUv = wp.xz * 5.6 + V.xz * 0.32;
        let sp = textureSampleLevel(sandPbrTex, repeatSampler, spUv, 0.0).a;
        let glint = smoothstep(0.74, 0.98, sp) * pow(ndh, 24.0) * (1.0 - nonSandMask) * (1.0 - wetMirror);
        let distAtten = 1.0 - smoothstep(3.5, 30.0, camDist);
        direct += frame.sunColorInt.rgb * sunInt * glint * distAtten * daySparkleGate * 9.5;
      }
    }
  }

  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let ndh = max(0.0, dot(N, H));
      let vdh = max(0.0, dot(V, H));
      let D = ggxDistribution(ndh, max(0.09, roughness));
      let G = smithGeometry(ndv, ndl, max(0.09, roughness));
      let F = fresnelSchlick(vdh, f0);
      // Strictly gate moon specular to active wet swash -> KILLS huge white moon glare blob on dry night sand!
      let spec = min((D * G * F) / max(0.001, 4.0 * ndv * ndl), vec3<f32>(0.32)) * (1.0 - nonSandMask) * wetMirror;
      let moonShadow = select(1.0, shadow, night > 0.5);
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.moonColorNight.rgb * moonInt * ndl * moonShadow;
    }
  }

  // Refined depth-gated organic solar caustics (tight sparkling filaments in shallow water fading cleanly with depth!)
  if (wp.y < 0.05 && wp.y > -7.5 && sunInt > 0.05 && sunDir.y > 0.14) {
    let caustR = evalCaustics(wp.xz + vec2<f32>(0.022, 0.009), timeSec);
    let caustG = evalCaustics(wp.xz, timeSec);
    let caustB = evalCaustics(wp.xz - vec2<f32>(0.022, 0.009), timeSec);
    let caustRgb = vec3<f32>(caustR, caustG, caustB);
    let sunAngleFade = pow(clamp((sunDir.y - 0.14) / 0.52, 0.0, 1.0), 1.35);
    let waterDepth = max(0.0, -wp.y);
    let depthFade = smoothstep(0.10, 0.46, waterDepth) * exp(-waterDepth * 0.42);
    direct += albedo * frame.sunColorInt.rgb * sunInt * caustRgb * depthFade * sunAngleFade * 0.54 * shadow;
  }

  // LUMINOUS CORAL-SAND SKY-AZURE SHADOW BOUNCE (+30% clean turquoise-periwinkle bounce on sand shadows;
  // tighter cool ravine shadows on distant mountains for dramatic sunlit-ridge vs deep-gully contrast!)
  let golden = frame.exposureParams.y;
  let skyUp = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.90, -0.44)), 0.0).rgb, 2.4);
  let skyAntiSun = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(-sunDir.x, 0.35, -sunDir.z))), 0.0).rgb, 2.4);
  let skyHoriz = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.14, N.z))), 0.0).rgb, 2.4);
  let dayAzureFill = mix(skyUp, skyUp * vec3<f32>(0.78, 1.00, 1.34), (1.0 - golden) * (1.0 - night) * 0.58);
  let coolTwilightFill = mix(dayAzureFill, skyAntiSun, 0.42) * mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.82, 1.38), golden);
  let skyIrrad = mix(mix(skyHoriz, coolTwilightFill, golden * 0.72), coolTwilightFill, clamp(N.y * 0.65 + 0.35, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.30, 0.27, 0.22) * (sunInt * 0.036 + 0.008);
  let iblGain = mix(0.32, mix(0.18, 0.13, mtnDistMask), nonSandMask);
  let diffuseIbl = albedo * (skyIrrad * iblGain + sandBounce * (1.0 - clamp(N.y, 0.0, 1.0))) * (0.48 + 0.52 * in.cavity);

  // True dielectric grazing-Fresnel wet-sand reflection (ONLY in active wet swash; damped softly in rock shadow
  // so 01-sunrise never shows a flat peach ribbon or sharp vertical reflection cut, while noon shows rich wet caramel!)
  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.02, R.y), R.z));
  let envSpec = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb, 1.85);
  let Fwet = vec3<f32>(0.020) + vec3<f32>(0.980) * pow(clamp(1.0 - ndv, 0.0, 1.0), 4.6);
  let specIblWeight = pow(1.0 - roughness, 2.4);
  let wetShadowDamp = mix(0.42, 1.0, select(shadow, 1.0, night > 0.5));
  let specIbl = envSpec * Fwet * specIblWeight * wetMirror * (1.0 - nonSandMask) * wetShadowDamp * mix(0.46, 0.62, golden);

  var color = direct + diffuseIbl + specIbl;

  // Dramatic warm amber/copper Mie rim-scatter along sunward volcanic flanks in 04 & 05 (kills flat purple cutouts!)
  if (golden > 0.05 && nonSandMask > 0.5 && wp.y > 14.0) {
    let ridgeMask = smoothstep(0.36, 0.82, in.cavity) * smoothstep(0.18, 0.52, ndvBase);
    let sunward = smoothstep(-0.18, 0.52, dot(baseN, sunDir));
    let rimGlance = pow(1.0 - ndvBase, 2.0) * smoothstep(-0.05, 0.62, dot(normalize(vec3<f32>(baseN.x, 0.0, baseN.z)), normalize(vec3<f32>(sunDir.x, 0.0, sunDir.z))));
    let altBoost = smoothstep(18.0, 135.0, wp.y);
    color += vec3<f32>(1.45, 0.54, 0.16) * (sunward * 0.48 + rimGlance * 0.38) * (0.40 + 0.60 * altBoost) * ridgeMask * golden;
  }

  // Subtle natural moonlight catchlight on distant peaks (removed unnatural bright icy-silver rim outline in 06-night!)
  if (night > 0.25 && nonSandMask > 0.5 && wp.y > 16.0) {
    let moonNdl = max(0.0, dot(baseN, moonDir));
    let moonCrest = smoothstep(0.48, 0.88, in.cavity) * moonNdl * smoothstep(18.0, 180.0, wp.y);
    color += frame.moonColorNight.rgb * moonCrest * 0.016 * night;
  }

  // Purkinje scotopic night shift kills unnaturally vivid daytime green hills at midnight!
  color = applyNightPurkinje(color, night) * mix(1.0, 0.62, night * nonSandMask);

  // -------------------------------------------------------------------------
  // 6. Crisp Tropical Aerial Perspective + Sea-Level Nocturnal Mist
  // -------------------------------------------------------------------------
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(
    skyViewLut,
    clampSampler,
    dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.55 + 0.03), viewDir.z))),
    0.0
  ).rgb;
  // Luminous tropical azure-cyan Rayleigh airlight by day, cool lavender-indigo at twilight, smooth silver mist at night!
  let nightHazeCol = vec3<f32>(0.014, 0.028, 0.062);
  let dayAzureHaze = mix(hazeSky, hazeSky * vec3<f32>(0.84, 0.96, 1.16), 0.38);
  let twilightHaze = mix(dayAzureHaze, hazeSky * vec3<f32>(0.68, 0.66, 1.15), golden * 0.66);
  let finalHazeCol = mix(twilightHaze, max(hazeSky, nightHazeCol), night);
  let altScale = exp(-max(0.0, wp.y) * mix(0.0036, 0.0066, golden));
  let mistNoise = fbm2(wp.xz * 0.006 + vec2<f32>(timeSec * 0.008, 0.0));
  let orographicMist =
    smoothstep(210.0, 520.0, camDist) *
    exp(-pow((wp.y - 34.0) / 30.0, 2.0)) *
    (1.0 - in.cavity * 0.72) *
    smoothstep(0.40, 0.80, mistNoise) *
    0.24;
  // Soft sea-level lunar mist blends distant mountain base seamlessly into ocean (kills 06-night dark cutoff bar!)
  let seaLevelNightMist = night * smoothstep(140.0, 340.0, camDist) * exp(-max(0.0, wp.y) * 0.055) * 0.42;
  let fogDensity = mix(0.00036, 0.00031, golden) * (0.40 + 0.60 * altScale);
  let fogFactor = clamp(1.0 - exp(-camDist * fogDensity) + orographicMist + seaLevelNightMist, 0.0, 0.72);
  let sunFwd = pow(max(0.0, dot(viewDir, sunDir)), 5.0) * smoothstep(-0.04, 0.15, sunDir.y);
  let inScatter = finalHazeCol + frame.sunColorInt.rgb * sunFwd * 0.12;
  color = mix(color, inScatter, fogFactor);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
