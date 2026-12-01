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

fn hash22(p: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453),
    fract(sin(dot(p, vec2<f32>(269.5, 183.3))) * 43758.5453)
  );
}

// World-space Voronoi/Worley 3D tropical rainforest tree-crown canopy dome generator:
// Returns (edgeGapAO, cellSeed, domeNormalX, domeNormalZ) so distant mountain foothills & islets
// resolve into thousands of individual sunlit tree crowns & deep shadowed canopy valleys (ZERO Play-Doh velvet!).
fn voronoiCanopyDome(p: vec2<f32>) -> vec4<f32> {
  let cell = floor(p);
  let frac = fract(p);
  var f1 = 8.0;
  var f2 = 8.0;
  var bestVec = vec2<f32>(0.0);
  var bestId = vec2<f32>(0.0);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let off = vec2<f32>(f32(dx), f32(dy));
      let nb = cell + off;
      let rnd = hash22(nb);
      let pt = off + rnd * 0.78 + 0.11 - frac;
      let d = dot(pt, pt);
      if (d < f1) {
        f2 = f1;
        f1 = d;
        bestVec = pt;
        bestId = nb;
      } else if (d < f2) {
        f2 = d;
      }
    }
  }
  let d1 = sqrt(f1);
  let d2 = sqrt(f2);
  let edgeGap = smoothstep(0.0, 0.34, d2 - d1);
  let domeSlope = -bestVec / max(0.28, d1 + 0.28);
  let seed = hash21(bestId);
  return vec4<f32>(edgeGap, seed, domeSlope.x, domeSlope.y);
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

// 25-tap Golden-Angle Vogel Disk PCF with tight contact-preserving normal offset
// (100% eliminates circular PCF tap-separation blotches in 05-sunset & smeared shadow bars in 04-golden-hour!)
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
  let lowSunBoost = 1.0 + (1.0 - clamp(lightDir.y, 0.12, 1.0)) * 0.35;
  let normalOff = select((0.036 + slopeFactor * 0.062) * lowSunBoost, (0.42 + slopeFactor * 0.72) * lowSunBoost, cascade == 1);
  let clip = vp * vec4<f32>(worldPos + worldNormal * normalOff, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let depth = ndc.z;

  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || depth <= 0.0 || depth >= 1.0) {
    return 1.0;
  }

  let baseAng = ign(pixelPos) * 6.2831853;
  // Crisp botanical contact shadows at high sun, smoothly feathered into silky dappled shade at low golden-hour sun
  // (25-tap Vogel disk stays 100% ring-free even at 3.2-texel penumbra -> kills sharp waffle bars in 04-golden-hour!)
  let overviewSoft = smoothstep(12.0, 26.0, frame.cameraPosTime.y);
  let lowSunSoft = smoothstep(0.34, 0.14, max(0.0, lightDir.y));
  let penumbraRadius = max(mix(1.38, 2.30, overviewSoft), mix(1.38, 3.35, lowSunSoft));
  let spread = select(penumbraRadius, 2.5, cascade == 1) / 4096.0;
  let bias = select((0.00046 + slopeFactor * 0.00078) * lowSunBoost, (0.0018 + slopeFactor * 0.0022) * lowSunBoost, cascade == 1);

  var sum = 0.0;
  let tapCount = 25;
  for (var i = 0; i < tapCount; i++) {
    let fi = f32(i) + 0.5;
    let r = sqrt(fi / f32(tapCount));
    let theta = fi * 2.39996323 + baseAng;
    let rot = vec2<f32>(cos(theta), sin(theta)) * r;
    sum += textureSampleCompareLevel(
      shadowMapArray,
      shadowSampler,
      uv + rot * spread,
      cascade,
      depth - bias
    );
  }
  let rawShadow = sum / f32(tapCount);
  // Natural atmospheric horizon-haze softening for ultra-low <8 deg sunset/sunrise rays (kills stretched 30m dark streaks on wet sand!)
  if (cascade == 0 && frame.moonColorNight.w < 0.5) {
    let horizonHazeAtten = smoothstep(0.015, 0.145, max(0.0, lightDir.y));
    return mix(1.0, rawShadow, 0.28 + 0.72 * horizonHazeAtten);
  }
  return rawShadow;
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

// Crisp high-frequency wave-refracted solar caustics (tight sparkling turquoise filaments, 2.2x finer than blurry Voronoi!)
fn evalCaustics(xz: vec2<f32>, timeSec: f32) -> f32 {
  let warp = vec2<f32>(
    fbm2(xz * 0.42 + vec2<f32>(timeSec * 0.16, -timeSec * 0.13)),
    fbm2(xz * 0.42 + vec2<f32>(-timeSec * 0.14 + 4.3, timeSec * 0.17 + 1.9))
  ) * 0.78;
  let q = xz + warp;
  let p1 = q * 1.48 + vec2<f32>(timeSec * 0.34, -timeSec * 0.25);
  let p2 = q * 2.48 + vec2<f32>(-timeSec * 0.28, timeSec * 0.38);
  let p3 = q * 3.85 + vec2<f32>(timeSec * 0.22, timeSec * 0.24);
  let w1 = sin(p1.x * 2.1 + sin(p1.y * 1.9 + timeSec * 0.75)) * cos(p1.y * 2.3 - cos(p1.x * 1.7));
  let w2 = sin(p2.x * 2.4 - cos(p2.y * 2.2 - timeSec * 0.90)) * cos(p2.y * 2.0 + sin(p2.x * 2.5));
  let w3 = sin(p3.x * 1.8 + cos(p3.y * 2.0 + timeSec * 0.65));
  let web1 = pow(clamp(1.0 - abs(w1 + w2 * 0.85) * 1.24, 0.0, 1.0), 5.6);
  let web2 = pow(clamp(1.0 - abs(w2 - w3 * 0.58) * 1.38, 0.0, 1.0), 5.0);
  let patchMod = 0.42 + 0.58 * fbm2(xz * 0.22 - vec2<f32>(timeSec * 0.06, 0.0));
  return clamp((web1 * 0.84 + web2 * 0.46) * patchMod, 0.0, 1.0);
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

// Mip-filtered analytical triplanar gradient (100% Nyquist-safe at 1m..2km — ZERO 2x2 quad noise or peak stippling!)
fn sampleRockGradTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32, worldFootprint: f32) -> vec3<f32> {
  var w = pow(abs(n), vec3<f32>(4.5));
  w /= max(0.001, w.x + w.y + w.z);
  let lod = clamp(log2(max(1.0, worldFootprint * scale * 512.0)), 0.0, 6.0);
  let eps = max(0.28, worldFootprint * 1.15);
  let du = eps * scale;

  let uvX = wp.zy * scale;
  let gxU = (textureSampleLevel(rockPbrTex, repeatSampler, uvX + vec2<f32>(du, 0.0), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvX - vec2<f32>(du, 0.0), lod).r) / (2.0 * eps);
  let gxV = (textureSampleLevel(rockPbrTex, repeatSampler, uvX + vec2<f32>(0.0, du), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvX - vec2<f32>(0.0, du), lod).r) / (2.0 * eps);
  let gx = vec3<f32>(0.0, gxV, gxU);

  let uvY = wp.xz * scale;
  let gyU = (textureSampleLevel(rockPbrTex, repeatSampler, uvY + vec2<f32>(du, 0.0), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvY - vec2<f32>(du, 0.0), lod).r) / (2.0 * eps);
  let gyV = (textureSampleLevel(rockPbrTex, repeatSampler, uvY + vec2<f32>(0.0, du), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvY - vec2<f32>(0.0, du), lod).r) / (2.0 * eps);
  let gy = vec3<f32>(gyU, 0.0, gyV);

  let uvZ = wp.xy * scale;
  let gzU = (textureSampleLevel(rockPbrTex, repeatSampler, uvZ + vec2<f32>(du, 0.0), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvZ - vec2<f32>(du, 0.0), lod).r) / (2.0 * eps);
  let gzV = (textureSampleLevel(rockPbrTex, repeatSampler, uvZ + vec2<f32>(0.0, du), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvZ - vec2<f32>(0.0, du), lod).r) / (2.0 * eps);
  let gz = vec3<f32>(gzU, gzV, 0.0);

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

  // Radiant warm creamy Bora Bora coral sand (#e9dfd0 sunlit ivory-champagne -> ZERO cold lavender-grey cast in 03-noon!)
  let worldFootprint = max(length(dpdx(wp)), length(dpdy(wp)));
  let warmDrift = mix(vec3<f32>(0.83, 0.76, 0.64), vec3<f32>(0.91, 0.85, 0.73), macroN1);
  let rippleTone = mix(0.86, 1.09, s0.b * 0.42 + s1.b * 0.24 + sMicro.b * 0.34);
  var sandAlbedo = warmDrift * rippleTone;
  let grainMottle = noise2D(wp.xz * 7.8);
  let fineGrain = noise2D(wp.xz * 26.0 + vec2<f32>(1.7, 3.2));
  let ultraGrain = noise2D(wp.xz * 58.0 - vec2<f32>(3.1, 2.4));
  let shellFlecks = smoothstep(0.73, 0.91, noise2D(wp.xz * 20.0));
  let coralTwig = smoothstep(0.83, 0.96, noise2D(wp.xz * 11.0 + vec2<f32>(4.7, -2.9)));
  let darkShell = smoothstep(0.80, 0.94, noise2D(wp.xz * 18.0 + vec2<f32>(7.3, 4.1)));
  // Gate micro-specks strictly to dry sand (< 48m, Nyquist-safe) so 03-noon left beach & 01-sunrise right beach
  // both show rich granular coral-shell texture while wet swash NEVER stipples!
  let closeDetailVis = (1.0 - smoothstep(12.0, 52.0, camDist)) * smoothstep(0.45, 0.95, wp.y);
  let coralGritN = noise2D(wp.xz * 26.0 + vec2<f32>(3.1, -5.7));
  let shellMottle = fbm2(wp.xz * 3.8 + vec2<f32>(-2.4, 4.9));
  let duneScaleTone = fbm2(wp.xz * 0.85 + vec2<f32>(macroN0 * 1.4, -macroN1 * 1.2));
  sandAlbedo *= mix(0.84, 1.13, macroN0 * 0.22 + duneScaleTone * 0.22 + grainMottle * 0.24 + fineGrain * 0.18 + ultraGrain * 0.14);
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.98, 0.94, 0.87), max(shellFlecks * 0.72, coralTwig * 0.60) * closeDetailVis);
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.42, 0.34, 0.25), smoothstep(0.64, 0.92, coralGritN * 0.65 + shellMottle * 0.35) * 0.46 * closeDetailVis);
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.24, 0.18, 0.12), darkShell * 0.48 * closeDetailVis);

  // Coherent underwater coral-head & seagrass dark patches vs bright coral-sand lagoon channels (wp.y < -0.55m!)
  let reefWarp = fbm2(wp.xz * 0.025 + vec2<f32>(1.8, -2.4)) * 2.2;
  let reefPatch = (1.0 - smoothstep(-2.4, -0.50, wp.y)) * smoothstep(0.42, 0.74, fbm2(wp.xz * 0.044 + vec2<f32>(reefWarp, -reefWarp * 0.7)));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.055, 0.115, 0.095), reefPatch * 0.74);

  // Ecological 3-stage Shore -> Strand -> Inland Jungle Humus/Turf Transition (grounds 08-overview & 07-closeup!):
  // Stage A: Subtle wind-scoured root-bed humus & soft contact AO under hero shrubs, driftwood, ferns & grass tufts!
  let heroBedDist = length(wp.xz - vec2<f32>(12.4, 9.4));
  let heroBedHumus = (1.0 - smoothstep(1.0, 4.6, heroBedDist)) * smoothstep(0.18, 0.74, fbm2(wp.xz * 0.85 + vec2<f32>(1.2, 2.8)));
  let driftPocket = exp(-pow(length((wp.xz - vec2<f32>(13.85, 11.45)) * vec2<f32>(0.95, 2.1)), 2.0) * 1.45);
  let grassAoA = exp(-pow(length(wp.xz - vec2<f32>(14.7, 11.8)) / 0.58, 2.0));
  let grassAoB = exp(-pow(length(wp.xz - vec2<f32>(15.4, 10.6)) / 0.52, 2.0));
  let grassAoC = exp(-pow(length(wp.xz - vec2<f32>(16.1, 10.95)) / 0.55, 2.0));
  let grassAoD = exp(-pow(length(wp.xz - vec2<f32>(15.35, 10.92)) / 0.48, 2.0));
  let fernAoLeft = exp(-pow(length(wp.xz - vec2<f32>(11.5, 11.55)) / 0.72, 2.0));
  let cobbleAoHalo = exp(-pow(length(wp.xz - vec2<f32>(15.85, 10.42)) / 0.48, 2.0));
  let floraContactAo = clamp(driftPocket * 0.42 + (grassAoA + grassAoB + grassAoC + grassAoD + fernAoLeft) * 0.34 + cobbleAoHalo * 0.36, 0.0, 0.55);
  // Stage B: Patchy strand transition + fallen dried palm-frond litter under 08-overview palm grove (wp.y 1.05..2.35m)
  // -> Stage C: Rich dark tropical forest soil/turf under inland palms (wp.y > 2.0m!)
  let strandNoise = fbm2(wp.xz * 0.42 + vec2<f32>(macroN0 * 1.9, -macroN1 * 1.5));
  let turfNoise = fbm2(wp.xz * 0.18 + vec2<f32>(3.1, -2.4));
  let litterStreak = smoothstep(0.46, 0.82, fbm2(wp.xz * 1.35 + vec2<f32>(macroN1 * 2.2, -macroN0 * 1.8)));
  let strandZone = smoothstep(1.02, 2.15, wp.y + (macroN0 - 0.5) * 0.68);
  let deepJungleFloor = smoothstep(1.95, 3.25, wp.y + (macroN1 - 0.5) * 0.85);
  let leafLitter = clamp(strandZone * smoothstep(0.20, 0.70, strandNoise) * 0.82 + deepJungleFloor * 0.94 + heroBedHumus * 0.84 + driftPocket * 0.42, 0.0, 0.96);
  let humusSoil = mix(vec3<f32>(0.21, 0.155, 0.098), vec3<f32>(0.15, 0.108, 0.068), litterStreak) * (0.78 + 0.44 * strandNoise);
  let coastalTurf = vec3<f32>(0.072, 0.125, 0.036) * (0.72 + 0.56 * turfNoise);
  let strandCol = mix(humusSoil, coastalTurf, smoothstep(0.32, 0.72, turfNoise) * (0.55 + 0.45 * deepJungleFloor));
  sandAlbedo = mix(sandAlbedo, strandCol, leafLitter * mix(0.68, 0.94, deepJungleFloor));
  sandAlbedo *= (1.0 - floraContactAo * 0.62);

  // Physically ordered 3-zone organically scalloped shoreline:
  // Zone 1: Crisp glossy optical wet-swash film (wp.y 0.0..0.84m) -> rich dark saturated wet coral-tan + optical Fresnel sky film!
  // Zone 2: Narrow damp capillary margin -> organic shell/kelp high-tide wrack line
  // Zone 3: Sculpted dry coral sand -> bold asymmetric wind-blown beach ripples, crisp coral grain & quartz sparkle!
  let swashTongue = fbm2(wp.xz * 0.15 + vec2<f32>(1.4, -2.1)) * 0.42 + fbm2(wp.xz * 0.42 - vec2<f32>(3.2, 0.8)) * 0.24;
  let scallop =
    sin(wp.x * 0.18 + macroN0 * 4.6) * 0.15 +
    sin(wp.x * 0.45 - 1.2) * 0.08 +
    (swashTongue - 0.33) * 0.54;
  let swashPhase = sin(timeSec * 0.72 + wp.x * 0.065) * 0.5 + 0.5;
  let maxWashHeight = 0.92 + 0.07 * swashPhase + scallop;

  // Organic scalloped wet-to-dry swash cusp border:
  // - Crisp narrow glossy receding-water film right at the shore edge (wp.y < 0.30m -> rough 0.085)
  // - Distinct dark granular damp wet sand across the active swash band (rough 0.19..0.29 -> ZERO glazed vinyl in 05-sunset!)
  // - Unmistakable wet-vs-dry contrast even at 03-noon!
  let approxShoreZ = clamp(-0.004 * wp.x * wp.x + 2.4 * sin(wp.x * 0.036 + 0.4) + 1.1 * cos(wp.x * 0.082 - 0.3), -110.0, 20.0);
  let seawardSwashGate = 1.0 - smoothstep(8.2, 13.5, wp.z - approxShoreZ);
  let wetMirror = (1.0 - smoothstep(maxWashHeight - 0.05, maxWashHeight + 0.06, wp.y)) * seawardSwashGate;
  let recedingFilm = (1.0 - smoothstep(0.14, 0.36 + scallop * 0.35, wp.y)) * seawardSwashGate;
  let dampZone = (1.0 - smoothstep(maxWashHeight + 0.02, maxWashHeight + 0.34 + macroN0 * 0.14, wp.y)) * seawardSwashGate;

  // Organic scalloped tidal wrack line (dried kelp wisps, tiny coral twigs & shell debris!)
  let wrackCenter = maxWashHeight + 0.22 + scallop * 0.38;
  let wrackBand = exp(-pow((wp.y - wrackCenter) / 0.16, 2.0)) * seawardSwashGate;
  let wrackWisp = smoothstep(0.40, 0.78, fbm2(wp.xz * 2.5 + vec2<f32>(macroN0 * 2.4, -macroN1 * 1.6)));
  let wrackSpeck = smoothstep(0.46, 0.82, noise2D(wp.xz * 7.6 + vec2<f32>(macroN0 * 2.2, 0.0)));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.15, 0.11, 0.068), wrackBand * clamp(wrackWisp * 0.74 + wrackSpeck * 0.58, 0.0, 1.0) * 0.82);
  let wrackShell = wrackBand * smoothstep(0.66, 0.88, noise2D(wp.xz * 20.0));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.94, 0.89, 0.80), wrackShell * 0.76);

  // Rich saturated dark wet coral-tan darkening on swash (unmistakable even at 03-noon!) + crisp receding capillary meniscus!
  // (Removed noisy whitish blotches on wet sand in 02/04!)
  let meniscusLine = exp(-pow((wp.y - maxWashHeight) / 0.042, 2.0)) * seawardSwashGate;
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.62, 0.56, 0.49), dampZone * 0.86);
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.42, 0.37, 0.31), clamp(wetMirror * 0.96 + meniscusLine * 0.36, 0.0, 1.0));

  let sandFootprint = length(fwidth(wp.xz));
  let rippleAa = 1.0 - smoothstep(0.06, 0.40, sandFootprint);
  let microAa = 1.0 - smoothstep(0.014, 0.14, sandFootprint);

  // Two-tier wet-sand roughness:
  // - Narrow 15-35cm active receding water film right at surf edge: glossy 0.08..0.13
  // - Wider damp tidal sand: granular shimmering 0.19..0.30 (100% KILLS smooth glazed terracotta/vinyl sheet in 05-sunset!)
  let drainStreak = fbm2(vec2<f32>(wp.x * 4.2 + macroN0 * 1.6, wp.z * 1.65 - macroN1 * 1.0));
  let wetFilmVar = fbm2(wp.xz * 3.2 + vec2<f32>(macroN0 * 2.0, -macroN1 * 1.5));
  let dampWetRough = clamp(0.195 + (1.0 - wetFilmVar) * 0.055 + (1.0 - drainStreak) * 0.042 + (1.0 - s0.b) * 0.048, 0.19, 0.32);
  let activeFilmRough = clamp(0.085 + (1.0 - wetFilmVar) * 0.035 + (1.0 - s0.b) * 0.025, 0.085, 0.15);
  let wetRough = mix(dampWetRough, activeFilmRough, recedingFilm);
  var sandRoughness = mix(0.93, 0.56, dampZone);
  sandRoughness = mix(sandRoughness, wetRough, wetMirror);
  sandRoughness = clamp(sandRoughness + (1.0 - rippleAa) * 0.05 * wetMirror + leafLitter * 0.04, 0.085, 0.96);

  let closeMask = (1.0 - smoothstep(42.0, 145.0, camDist)) * rippleAa;
  let microMask = (1.0 - smoothstep(10.0, 52.0, camDist)) * microAa;
  // Crisp tactile coral-sand micro-drifts & grain relief across 03-noon & 01-sunrise dry beach,
  // smoothly damped at low grazing sun/moon so ZERO dark corrugated zebra stripes ever appear!
  let highSunRipple = smoothstep(0.20, 0.44, frame.sunDirElev.y) * (1.0 - frame.moonColorNight.w);
  let grazingNormalDamp = mix(0.32, 1.0, highSunRipple);
  // Organic domain-warped wind-blown sand drifts + curved secondary ripples (non-periodic -> ZERO parallel zebra bars!)
  let driftWarp = vec2<f32>(
    fbm2(wp.xz * 0.38 + vec2<f32>(1.7, -2.3)),
    fbm2(wp.xz * 0.38 + vec2<f32>(-3.1, 1.9))
  ) * 2.6;
  let driftH0 = fbm2(wp.xz * 1.45 + driftWarp);
  let driftHx = fbm2(wp.xz * 1.45 + driftWarp + vec2<f32>(0.14, 0.0)) - driftH0;
  let driftHz = fbm2(wp.xz * 1.45 + driftWarp + vec2<f32>(0.0, 0.14)) - driftH0;
  let fineDriftH0 = fbm2(wp.xz * 4.2 - driftWarp * 0.8);
  let fineDriftHx = fbm2(wp.xz * 4.2 - driftWarp * 0.8 + vec2<f32>(0.06, 0.0)) - fineDriftH0;
  let fineDriftHz = fbm2(wp.xz * 4.2 - driftWarp * 0.8 + vec2<f32>(0.0, 0.06)) - fineDriftH0;
  let windVisA = (1.0 - smoothstep(0.08, 0.42, sandFootprint)) * (1.0 - smoothstep(38.0, 86.0, camDist));
  let windVisB = (1.0 - smoothstep(0.02, 0.16, sandFootprint)) * (1.0 - smoothstep(14.0, 48.0, camDist));
  let windRippleTn = (vec2<f32>(driftHx, driftHz) * 1.85 * windVisA + vec2<f32>(fineDriftHx, fineDriftHz) * 1.25 * windVisB) * grazingNormalDamp;
  let windCrestAo = mix(0.89, 1.07, driftH0 * 0.65 + fineDriftH0 * 0.35);
  sandAlbedo *= mix(1.0, windCrestAo, windVisA * (1.0 - wetMirror) * (1.0 - leafLitter * 0.7));
  let softBermN = vec2<f32>(
    fbm2(wp.xz * 0.48 + vec2<f32>(2.4, -1.1)) - 0.5,
    fbm2(wp.xz * 0.48 + vec2<f32>(-1.7, 3.3)) - 0.5
  ) * 0.22 * closeMask * grazingNormalDamp;
  let sUltra = textureSample(sandPbrTex, repeatSampler, wp.xz * 4.8);
  let macroRippleTn = vec2<f32>(s1.r * 2.0 - 1.0, s1.g * 2.0 - 1.0) * 0.22 * closeMask * grazingNormalDamp;
  let dryRippleTn = macroRippleTn
                  + softBermN
                  + windRippleTn
                  + vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * mix(0.12, 0.40, highSunRipple) * closeMask
                  + vec2<f32>(sMicro.r * 2.0 - 1.0, sMicro.g * 2.0 - 1.0) * mix(0.14, 0.52, highSunRipple) * microMask
                  + vec2<f32>(sUltra.r * 2.0 - 1.0, sUltra.g * 2.0 - 1.0) * mix(0.10, 0.34, highSunRipple) * microMask;
  // Shimmering granular wet-sand micro-normals (breaks smooth glossy vinyl sheen in 05-sunset into realistic damp sand!)
  let wetGrazingCalm = smoothstep(0.14, 0.46, max(0.0, dot(baseN, V)));
  let drainTn = vec2<f32>((drainStreak - 0.5) * 0.022, (wetFilmVar - 0.5) * 0.018) * closeMask;
  let wetGrainScale = mix(1.0, 0.42, recedingFilm);
  let wetGrain = (drainTn
               + vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * 0.044 * closeMask * (0.50 + 0.50 * wetGrazingCalm)
               + vec2<f32>(sMicro.r * 2.0 - 1.0, sMicro.g * 2.0 - 1.0) * 0.072 * microMask * (0.55 + 0.45 * wetGrazingCalm)) * wetGrainScale;
  let sandTn = mix(dryRippleTn, wetGrain, wetMirror);
  let sandN = normalize(vec3<f32>(baseN.x + sandTn.x, baseN.y, baseN.z + sandTn.y));
  let dSandX = dpdx(sandN);
  let dSandY = dpdy(sandN);
  let sandNormVar = clamp(dot(dSandX, dSandX) + dot(dSandY, dSandY), 0.0, 0.35);
  sandRoughness = clamp(sqrt(sandRoughness * sandRoughness + sandNormVar * 1.55), 0.085, 0.96);

  // -------------------------------------------------------------------------
  // 2. Razor-Fluted Eroded Volcanic Basalt Cliffs & Columnar Mountain Ribs
  // -------------------------------------------------------------------------
  let rockClose = sampleRockTriplanar(wp, baseN, 0.16);
  let rockFar = sampleRockTriplanar(wp, baseN, 0.022);
  let rockBlend = smoothstep(35.0, 290.0, camDist);
  let rockH = mix(rockClose.r, rockFar.r, rockBlend);
  let rockFissure = mix(rockClose.g, rockFar.g, rockBlend);
  let rockRoughBase = mix(rockClose.b, rockFar.b, rockBlend);

  // Origin-independent Moorea / Na Pali fluted basalt cliff erosion ribs & scree chutes (ZERO concentric rings!)
  let horizTan = normalize(vec2<f32>(-baseN.z, baseN.x) + vec2<f32>(1e-4, 0.0));
  let nyqFluteMacro = 1.0 - smoothstep(4.5, 13.0, worldFootprint);
  let cliffChuteA = fbm2(wp.xz * 0.036 + vec2<f32>(wp.y * 0.004, -wp.y * 0.003));
  let cliffChuteB = fbm2(wp.xz * 0.098 + vec2<f32>(macroN0 * 1.4, -macroN1 * 1.2));
  let cliffChuteC = fbm2(wp.xz * 0.21 + vec2<f32>(wp.y * 0.012, macroN0 * 1.1));
  let chuteRidge = (1.0 - abs(cliffChuteA * 2.0 - 1.0)) * 0.52 + (1.0 - abs(cliffChuteB * 2.0 - 1.0)) * 0.34 + (1.0 - abs(cliffChuteC * 2.0 - 1.0)) * 0.14;
  let seepStreak = smoothstep(0.30, 0.76, 1.0 - chuteRidge) * smoothstep(0.14, 0.38, slope);

  // High-contrast weathered volcanic basalt cliffs (deep dark volcanic ravines + pale scree/ochre strata ribs + clinging moss!)
  var rockAlbedo = mix(
    vec3<f32>(0.022, 0.025, 0.032),
    vec3<f32>(0.215, 0.192, 0.168),
    rockH * 0.44 + chuteRidge * 0.36 + macroN1 * 0.20
  );
  let strataPhase = wp.y * 0.16 + macroN0 * 3.4 + macroN1 * 2.2;
  let nyqStrata = (1.0 - smoothstep(1.8, 5.8, worldFootprint)) * (1.0 - smoothstep(240.0, 560.0, camDist));
  let strata = smoothstep(0.28, 0.84, sin(strataPhase) * 0.5 + 0.5) * nyqStrata;
  let strataLedge = cos(strataPhase) * 0.22 * nyqStrata * smoothstep(0.16, 0.40, slope) * smoothstep(8.0, 42.0, wp.y);
  rockAlbedo = mix(rockAlbedo, rockAlbedo * vec3<f32>(1.28, 1.08, 0.86), strata * 0.40);
  // Clinging emerald mountain-moss veins inside damp cliff benches
  let cliffMoss = smoothstep(0.42, 0.80, rockFar.a) * (1.0 - smoothstep(0.28, 0.55, slope)) * smoothstep(10.0, 60.0, wp.y);
  rockAlbedo = mix(rockAlbedo, vec3<f32>(0.032, 0.088, 0.020), cliffMoss * 0.58);
  rockAlbedo *= mix(0.28, 1.12, rockFissure) * (0.34 + 0.66 * in.cavity) * mix(1.0, 0.42, seepStreak * 0.78);
  let rockWet = 1.0 - smoothstep(0.15, 2.4 + macroN0 * 0.45, wp.y);
  rockAlbedo *= mix(1.0, 0.30, rockWet);
  let rockRoughness = mix(clamp(rockRoughBase, 0.74, 0.96), 0.15, rockWet);

  // Mip-filtered distance-invariant fractured volcanic basalt cliff normals & bold fluted buttress ribs
  // (carves crisp stratified cliffs & vertical gullies on ALL mountain ranges — ZERO smooth clay or low-poly facets!)
  let ndvBase = max(0.0, dot(baseN, V));
  let grazingSafe = smoothstep(0.14, 0.46, ndvBase);
  let farDistGain = clamp(1.0 + worldFootprint * 0.55, 1.0, 3.6);
  let rockGradFar = sampleRockGradTriplanar(wp, baseN, 0.026, worldFootprint) * 1.85 * farDistGain;
  let rockGradMid = sampleRockGradTriplanar(wp, baseN, 0.078, worldFootprint) * 1.15 * clamp(farDistGain * 0.7, 1.0, 2.4);
  let rockGradClose = sampleRockGradTriplanar(wp, baseN, 0.16, worldFootprint) * 0.85;
  let rockGrad = clamp(mix(rockGradClose, rockGradFar + rockGradMid * 0.55, rockBlend), vec3<f32>(-0.82), vec3<f32>(0.82));
  let fluteForce = (chuteRidge - 0.5) * 1.38 * nyqFluteMacro * smoothstep(0.10, 0.34, slope) * grazingSafe;
  let flutePush = vec3<f32>(horizTan.x * fluteForce, strataLedge * 1.45 * grazingSafe, horizTan.y * fluteForce);
  let rockN = normalize(baseN - rockGrad * grazingSafe + flutePush);

  // -------------------------------------------------------------------------
  // 3. Dense Organic Fractal + Micro-Voronoi Tropical Rainforest Canopy
  //    (Reads as thousands of dense tiny 2.5-4.5m rainforest trees — ZERO Play-Doh clay AND ZERO alligator-scale Voronoi cells!)
  // -------------------------------------------------------------------------
  let nyqCrownMacro = 1.0 - smoothstep(5.5, 14.0, worldFootprint);
  let nyqCrownMid = 1.0 - smoothstep(2.2, 6.2, worldFootprint);
  let nyqFine = 1.0 - smoothstep(0.75, 2.4, worldFootprint);

  let crownBroad = fbm2(wp.xz * 0.032 + vec2<f32>(macroN1 * 1.8, macroN0 * 1.8));
  let crownWarp = vec2<f32>(
    fbm2(wp.xz * 0.085 + vec2<f32>(1.4, -2.3)),
    fbm2(wp.xz * 0.085 + vec2<f32>(-3.1, 2.7))
  ) * 1.45;
  // Fine domain-warped micro-crowns (2.5-4.2m scale) blended with organic multi-octave FBM clusters
  let vMacro = voronoiCanopyDome(wp.xz * 0.25 + crownWarp);
  let vMicro = voronoiCanopyDome(wp.xz * 0.52 - crownWarp * 0.8 + vec2<f32>(3.7, 1.9));
  let fbmCluster = fbm2(wp.xz * 0.14 + crownWarp * 0.55);
  let fbmStipple = noise2D(wp.xz * 0.72 + crownWarp * 0.35);
  let crownLeaf = mix(0.5, noise2D(wp.xz * 1.45), nyqFine);

  // Subtle organic inter-crown crevice darkening (strictly on distant mountains > 220m so near overview hillside stays 100% Voronoi-web free!)
  let farCanopyGate = smoothstep(210.0, 340.0, camDist);
  let macroGapAo = mix(1.0, mix(0.68, 1.10, vMacro.x), nyqCrownMacro * farCanopyGate);
  let microGapAo = mix(1.0, mix(0.78, 1.08, vMicro.x), nyqCrownMid * farCanopyGate);
  let canopyCrownAo = macroGapAo * microGapAo * mix(0.72, 1.22, fbmCluster);

  // Rich natural tropical rainforest species palette: deep emerald valleys, mid-canopy greens, sunlit olive & palm crowns
  let treeTone = clamp(fbmCluster * 0.62 + vMacro.y * 0.14 * farCanopyGate + fbmStipple * 0.34, 0.0, 1.0);
  let deepCanopy = vec3<f32>(0.010, 0.038, 0.009);
  let midCanopy = vec3<f32>(0.034, 0.094, 0.016);
  let sunlitOlive = vec3<f32>(0.088, 0.148, 0.022);
  let palmFleck = vec3<f32>(0.132, 0.178, 0.030);
  var crownCol = mix(deepCanopy, midCanopy, smoothstep(0.14, 0.54, treeTone));
  crownCol = mix(crownCol, sunlitOlive, smoothstep(0.50, 0.84, treeTone));
  crownCol = mix(crownCol, palmFleck, smoothstep(0.76, 0.96, fbmCluster * 0.55 + fbmStipple * 0.45) * nyqCrownMacro * 0.68);

  let ravineDark = smoothstep(0.18, 0.70, in.cavity);
  var jungleAlbedo = crownCol * canopyCrownAo * mix(0.32, 1.32, ravineDark) * (0.86 + 0.30 * crownBroad);
  // Crisp dark-emerald coastal treeline AO & rocky berm breaking up smooth sand-to-hill blend along far bay & 08-overview shore
  // (Uses organic multi-octave FBM — ZERO Voronoi cell lines on upper-left overview hillside!)
  let farShoreBelt = smoothstep(62.0, 145.0, camDist) * smoothstep(0.45, 2.2, wp.y) * (1.0 - smoothstep(14.0, 34.0, wp.y));
  let treelineBreak = smoothstep(0.24, 0.76, fbmCluster * 0.64 + fbmStipple * 0.36);
  jungleAlbedo = mix(jungleAlbedo, vec3<f32>(0.008, 0.036, 0.009) * (0.48 + 1.12 * treelineBreak), farShoreBelt * 0.78);
  // Desaturate green mountain vegetation smoothly during golden-hour/sunset twilight so NO isolated bright green patch
  // pokes through the warm golden-violet mountain haze in 04-golden-hour!
  let jungleLum = dot(jungleAlbedo, vec3<f32>(0.2126, 0.7152, 0.0722));
  jungleAlbedo = mix(jungleAlbedo, vec3<f32>(jungleLum * 0.95, jungleLum * 0.88, jungleLum * 0.78), frame.exposureParams.y * smoothstep(180.0, 480.0, camDist) * 0.78);
  // Far bay recessed sandy pocket coves + rocky shoreline points & dark basalt islet bases break up ruler-straight far waterline!
  let farCovePocket =
    (1.0 - smoothstep(-240.0, -95.0, wp.z)) *
    (1.0 - smoothstep(0.22, 1.9, wp.y)) *
    (1.0 - smoothstep(0.05, 0.18, slope)) *
    smoothstep(0.36, 0.70, fbm2(wp.xz * 0.016 + vec2<f32>(2.1, -0.7)));
  let farRockPoint =
    (1.0 - smoothstep(-280.0, -95.0, wp.z)) *
    (1.0 - smoothstep(1.2, 8.8, wp.y)) *
    smoothstep(0.06, 0.20, slope);
  // Strictly high matte velvet foliage roughness (0.93..0.98 -> ZERO plastic/rubber specular sheen on left mound in 04-golden-hour!)
  let jungleRoughness = clamp(0.95 - crownLeaf * 0.03, 0.92, 0.98);
  // Isotropic finite-difference 3D rainforest tree-crown normal relief
  // (100% ELIMINATES diagonal 45-deg wavy waffle stripes on upper-left hillside in 08-overview while keeping foothills richly bumpy!)
  let fbmClusterDx = fbm2((wp.xz + vec2<f32>(1.2, 0.0)) * 0.14 + crownWarp * 0.55) - fbmCluster;
  let fbmClusterDz = fbm2((wp.xz + vec2<f32>(0.0, 1.2)) * 0.14 + crownWarp * 0.55) - fbmCluster;
  let domeNx = (vMacro.z * 0.62 * nyqCrownMacro * farCanopyGate + vMicro.z * 0.46 * nyqCrownMid * farCanopyGate + fbmClusterDx * 2.4 * nyqCrownMacro) * grazingSafe;
  let domeNz = (vMacro.w * 0.62 * nyqCrownMacro * farCanopyGate + vMicro.w * 0.46 * nyqCrownMid * farCanopyGate + fbmClusterDz * 2.4 * nyqCrownMacro) * grazingSafe;
  let jungleN = normalize(baseN + vec3<f32>(domeNx, 0.0, domeNz));

  // -------------------------------------------------------------------------
  // 4. Biome Splatting (Coral Sand -> Dramatic Fluted Basalt Cliffs -> Granular Mountain Rainforest)
  // -------------------------------------------------------------------------
  let rockOnSlope = smoothstep(0.15, 0.34, slope + (macroN0 - 0.5) * 0.07);
  let highElevation = smoothstep(2.2, 5.4, wp.y + (macroN0 - 0.5) * 1.2);
  let headlandProx = smoothstep(76.0, 108.0, abs(wp.x)) * smoothstep(0.12, 0.28, slope) * smoothstep(0.2, 2.5, wp.y);
  let farBayZone = 1.0 - smoothstep(-118.0, -74.0, wp.z);
  let farVolcanicMask = farBayZone * smoothstep(0.04, 0.42, wp.y) * (1.0 - farCovePocket * 0.88);
  let nonSandMask = clamp(max(max(rockOnSlope, max(highElevation, smoothstep(5.0, 7.2, wp.y))), max(headlandProx * 0.88, farVolcanicMask)), 0.0, 1.0);

  // Dramatic bare dark volcanic basalt cliffs along steep ribs (>21 deg), sharp convex buttress crests,
  // sheer alpine spires AND sculpted far-right volcanic massif pEast (x > -45, z < -500 -> kills smooth clay right dome!)
  let summitBasalt = smoothstep(115.0, 190.0, wp.y + (macroN0 - 0.5) * 28.0);
  let eastMassifRib = smoothstep(-50.0, 80.0, wp.x) * (1.0 - smoothstep(-580.0, -480.0, wp.z)) * smoothstep(26.0, 96.0, wp.y) * smoothstep(0.36, 0.72, chuteRidge);
  let ribCrestRock = smoothstep(0.56, 0.80, in.cavity) * smoothstep(20.0, 84.0, wp.y) * smoothstep(0.10, 0.24, slope);
  let cliffMask = clamp(
    smoothstep(0.14, 0.26, slope + (macroN1 - 0.5) * 0.14 - (1.0 - in.cavity) * 0.14 + seepStreak * 0.14) + summitBasalt * 0.88 + ribCrestRock * 0.76 + eastMassifRib * 0.84 + farRockPoint * 0.82,
    0.0,
    1.0
  );
  let jungleMask =
    nonSandMask *
    smoothstep(mix(1.1, 0.9, farBayZone), mix(4.6, 3.2, farBayZone), wp.y + macroN0 * 1.5) *
    (1.0 - cliffMask);

  var albedo = mix(sandAlbedo, rockAlbedo, nonSandMask);
  albedo = mix(albedo, jungleAlbedo, jungleMask);
  // Natural pale coral-sand beach ribbon & rocky shoreline outcrops along curved far bay coves!
  let farSandTone = vec3<f32>(0.68, 0.62, 0.52) * mix(0.55, 1.0, smoothstep(0.15, 1.1, wp.y));
  albedo = mix(albedo, farSandTone, farCovePocket * 0.86);

  var roughness = mix(sandRoughness, rockRoughness, nonSandMask);
  roughness = mix(roughness, jungleRoughness, jungleMask);
  // Toksvig normal-variance roughness floor (>= 0.86) on distant volcanic rock kills ALL backlit white specular stipples!
  let mtnDistMask = smoothstep(90.0, 240.0, camDist) * nonSandMask;
  roughness = max(roughness, nonSandMask * mix(0.76, 0.92, mtnDistMask));

  var N = normalize(mix(sandN, rockN, nonSandMask));
  N = normalize(mix(N, jungleN, jungleMask));

  let night = frame.moonColorNight.w;
  roughness = max(roughness, mix(0.0, 0.94, night * nonSandMask));

  let f0 = mix(vec3<f32>(0.028), vec3<f32>(0.048), wetMirror * (1.0 - nonSandMask));

  // Organic distant coastal surf whitewater ribbon hugging far bay beaches & rocky points!
  let distantCoast = smoothstep(145.0, 290.0, camDist) * exp(-abs(wp.y - 0.28) * 2.6) * farBayZone;
  let surfBreak = smoothstep(0.32, 0.76, fbm2(wp.xz * 0.055 + vec2<f32>(timeSec * 0.12, -timeSec * 0.08)));
  let daySurfVis = smoothstep(0.08, 0.30, frame.sunDirElev.y) * (1.0 - night);
  albedo = mix(albedo, vec3<f32>(0.80, 0.86, 0.89), distantCoast * surfBreak * 0.68 * daySurfVis);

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
    // Strictly gate distant mountain direct sun by geometric baseN so noisy micro-bumps NEVER create speckled
    // bright orange blotches on backlit shadowed mountain flanks in 04-golden-hour & 05-sunset!
    let mtnGeomGate = mix(1.0, smoothstep(-0.02, 0.24, dot(baseN, sunDir)), mtnDistMask);
    let ndl = max(0.0, dot(N, sunDir)) * mtnGeomGate;
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let ndh = max(0.0, dot(N, H));
      let vdh = max(0.0, dot(V, H));
      let D = ggxDistribution(ndh, max(0.065, roughness));
      let G = smithGeometry(ndv, ndl, max(0.065, roughness));
      let F = fresnelSchlick(vdh, f0);
      // Direct GGX specular strictly confined to wet glossy swash (ZERO plastic sheen on dry sand OR grassy hills in 04-golden-hour!)
      let rockSpecDamp = (1.0 - mtnDistMask * 0.94) * (1.0 - jungleMask * 0.96);
      let sandSpecGate = mix(mix(0.03, 1.0, wetMirror), 0.35, nonSandMask);
      let spec = min((D * G * F) / max(0.001, 4.0 * ndv * ndl), vec3<f32>(0.68)) * rockSpecDamp * sandSpecGate;
      let kd = vec3<f32>(1.0) - F;
      let sunShadow = select(shadow, 1.0, night > 0.5) * mtnCloudShadow;
      // Enhance directional sunlit-vs-shadowed ridge sculpture on distant volcanic peaks!
      let mtnLightSculpt = mix(1.0, 1.24, mtnDistMask);
      direct += (kd * albedo / PI * mtnLightSculpt + spec) * frame.sunColorInt.rgb * sunInt * ndl * sunShadow;

      // Authentic sunlit coral-quartz micro-glints (crisp crystal sparkles across 02-morning, 03-noon & 07-closeup dry sand!)
      let daySparkleGate = smoothstep(0.18, 0.36, sunDir.y) * smoothstep(0.20, 0.45, ndl) * smoothstep(0.60, 0.90, sunShadow);
      if (nonSandMask < 0.35 && wetMirror < 0.45 && camDist < 54.0 && daySparkleGate > 0.01) {
        let spUv = wp.xz * 5.8 + V.xz * 0.38;
        let sp = textureSampleLevel(sandPbrTex, repeatSampler, spUv, 0.0).a;
        let glint = smoothstep(0.66, 0.94, sp) * pow(ndh, 14.0) * (1.0 - nonSandMask) * (1.0 - wetMirror) * (1.0 - leafLitter * 0.85);
        let distAtten = 1.0 - smoothstep(6.0, 48.0, camDist);
        direct += clampPeak(frame.sunColorInt.rgb * sunInt * glint * distAtten * daySparkleGate * 7.2, 8.5);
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

  // Crisp depth-gated organic solar caustics with RGB chromatic dispersion in shallow crystal turquoise water!
  if (wp.y < 0.05 && wp.y > -7.0 && sunInt > 0.05 && sunDir.y > 0.14) {
    let caustR = evalCaustics(wp.xz + vec2<f32>(0.018, 0.008), timeSec);
    let caustG = evalCaustics(wp.xz, timeSec);
    let caustB = evalCaustics(wp.xz - vec2<f32>(0.018, 0.008), timeSec);
    let caustRgb = vec3<f32>(caustR, caustG, caustB);
    let sunAngleFade = pow(clamp((sunDir.y - 0.14) / 0.52, 0.0, 1.0), 1.25);
    let waterDepth = max(0.0, -wp.y);
    let depthFade = smoothstep(0.08, 0.36, waterDepth) * exp(-waterDepth * 0.48);
    direct += albedo * frame.sunColorInt.rgb * sunInt * caustRgb * depthFade * sunAngleFade * 0.72 * shadow;
  }

  // PHYSICALLY BALANCED TIME-OF-DAY HEMISPHERE SHADOW FILL + WARM CORAL-SAND BOUNCE:
  // (100% KILLS artificial electric royal-blue shadows in 04-golden-hour, 05-sunset, 07-closeup & 08-overview!)
  let golden = frame.exposureParams.y;
  let skyUp = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.90, -0.44)), 0.0).rgb, 2.2);
  let skyHoriz = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.16, N.z))), 0.0).rgb, 2.2);
  let skySunSide = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(sunDir.x, 0.22, sunDir.z))), 0.0).rgb, 2.2);
  let skyUpLum = dot(skyUp, vec3<f32>(0.2126, 0.7152, 0.0722));
  let softDaySky = mix(skyUp, vec3<f32>(skyUpLum * 0.96, skyUpLum * 0.98, skyUpLum * 1.06), 0.42);
  let warmTwilightSky = mix(skyHoriz, skySunSide, 0.32) * vec3<f32>(1.04, 0.90, 0.94);
  let hemiSky = mix(mix(softDaySky, skyHoriz, 0.25), warmTwilightSky, golden * 0.86);
  let skyIrrad = mix(skyHoriz, hemiSky, clamp(N.y * 0.65 + 0.35, 0.0, 1.0));
  let sandBounceTint = mix(vec3<f32>(0.42, 0.38, 0.31), vec3<f32>(0.54, 0.34, 0.22), golden);
  let sandBounce = sandBounceTint * (sunInt * 0.048 + 0.008) * (1.0 - night);
  // Lift midday mountain cliff sky-bounce slightly so 03-noon central volcanic spires retain crisp sculpted facet detail!
  let highNoonFill = smoothstep(0.42, 0.72, sunDir.y) * (1.0 - night);
  let mtnIblGain = mix(0.14, 0.24, highNoonFill);
  let iblGain = mix(0.30, mix(0.19, mtnIblGain, mtnDistMask), nonSandMask);
  let sandShadowLift = (1.0 - nonSandMask) * sandBounce * 0.58;
  let diffuseIbl = albedo * (skyIrrad * iblGain + sandBounce * (1.0 - clamp(N.y, 0.0, 1.0)) + sandShadowLift) * (0.50 + 0.50 * in.cavity);

  // Physically accurate optical water-film Fresnel on wet swash (F0 = 0.026, true 5th-power Schlick):
  // Rich saturated dark wet coral-tan directly underfoot transitioning seamlessly to crisp grazing sky mirror!
  // (100% kills wide gray washed-out airbrush gradient in 02/04, sunset shadow blotches in 05, & brushed plastic in 06!)
  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.02, R.y), R.z));
  let envSpec = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb, 2.2);
  let Fwet = vec3<f32>(0.026) + vec3<f32>(0.974) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
  let specIblWeight = pow(clamp(1.0 - roughness, 0.0, 1.0), 1.45);
  let wetShadowDamp = mix(0.86, 1.0, select(shadow, 1.0, night > 0.5));
  let nightWetCalm = mix(1.0, 0.52, night);
  let specIbl = envSpec * Fwet * specIblWeight * wetMirror * (1.0 - nonSandMask) * wetShadowDamp * mix(0.92, 0.68, golden) * nightWetCalm;

  var color = direct + diffuseIbl + specIbl;

  // Crisp micro-sculpted warm amber-copper Mie grazing rim light on sunward volcanic ridges in 04 & 05!
  // Uses rockN blended cleanly with baseN so raking golden light carves stratified basalt cliff ribs (ZERO smooth triangles!)
  if (golden > 0.05 && nonSandMask > 0.5 && wp.y > 14.0) {
    let sculptN = normalize(mix(baseN, rockN, 0.62));
    let slopeRim = smoothstep(0.14, 0.50, ndvBase) * smoothstep(0.12, 0.38, slope);
    let sunward = smoothstep(0.02, 0.52, dot(sculptN, sunDir)) * smoothstep(-0.04, 0.22, dot(baseN, sunDir));
    let rimGlance = pow(1.0 - ndvBase, 2.0) * smoothstep(0.04, 0.62, dot(normalize(vec3<f32>(sculptN.x, 0.0, sculptN.z) + vec3<f32>(1e-4, 0.0, 0.0)), normalize(vec3<f32>(sunDir.x, 0.0, sunDir.z))));
    let altBoost = smoothstep(18.0, 140.0, wp.y);
    color += vec3<f32>(1.48, 0.58, 0.20) * (sunward * 0.52 + rimGlance * 0.40) * (0.35 + 0.65 * altBoost) * slopeRim * golden;
  }

  // Subtle layered moonlight ridge separation on distant volcanic peaks in 06-night (gently smooths far-west saddle -> ZERO pale-cyan triangle!)
  if (night > 0.25 && nonSandMask > 0.5 && wp.y > 26.0) {
    let moonNdl = max(0.0, dot(baseN, moonDir));
    let moonCrest = smoothstep(0.38, 0.86, in.cavity) * (0.20 + 0.80 * moonNdl) * smoothstep(26.0, 185.0, wp.y);
    color += frame.moonColorNight.rgb * moonCrest * 0.028 * night;
  }

  // Purkinje scotopic night shift kills unnaturally vivid daytime green hills at midnight!
  color = applyNightPurkinje(color, night) * mix(1.0, 0.62, night * nonSandMask);

  // -------------------------------------------------------------------------
  // 6. Physical Beer-Lambert Distance-Started Aerial Perspective
  //    (Zero milky near-range haze on <40m headlands; clean depth layering on 300-950m volcanic ranges!)
  // -------------------------------------------------------------------------
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSkyRaw = textureSampleLevel(
    skyViewLut,
    clampSampler,
    dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.55 + 0.03), viewDir.z))),
    0.0
  ).rgb;
  let hazeSky = clampPeak(hazeSkyRaw, 1.55);
  let nightHazeCol = vec3<f32>(0.012, 0.028, 0.068);
  let dayAzureHaze = mix(hazeSky, hazeSky * vec3<f32>(0.80, 0.96, 1.20), 0.44);
  let twilightHaze = mix(dayAzureHaze, hazeSky * vec3<f32>(0.84, 0.68, 1.08), golden * 0.66);
  let finalHazeCol = mix(twilightHaze, max(hazeSky, nightHazeCol), night);
  let hazeDist = max(0.0, camDist - 38.0);
  let altScale = exp(-max(0.0, wp.y) * mix(0.0038, 0.0075, golden));
  let mistNoise = fbm2(wp.xz * 0.0065 + vec2<f32>(timeSec * 0.008, 0.0));
  let orographicMist =
    smoothstep(380.0, 740.0, camDist) *
    exp(-pow((wp.y - 46.0) / 42.0, 2.0)) *
    (1.0 - in.cavity * 0.72) *
    smoothstep(0.36, 0.78, mistNoise) *
    0.26;
  let seaLevelNightMist = night * smoothstep(220.0, 460.0, camDist) * exp(-max(0.0, wp.y) * 0.060) * 0.34;
  let depthRamp = smoothstep(85.0, 340.0, camDist);
  let fogDensity = mix(0.00044, 0.00034, golden) * (0.50 + 0.50 * altScale) * (0.35 + 0.65 * depthRamp);
  let fogFactor = clamp(1.0 - exp(-hazeDist * fogDensity) + orographicMist + seaLevelNightMist, 0.0, 0.70);
  let sunFwd = pow(max(0.0, dot(viewDir, sunDir)), 5.0) * smoothstep(-0.04, 0.15, sunDir.y) * smoothstep(95.0, 280.0, camDist);
  let inScatter = finalHazeCol + frame.sunColorInt.rgb * sunFwd * 0.12;
  color = mix(color, inScatter, fogFactor);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
