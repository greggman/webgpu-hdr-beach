// AAA Procedural Island Terrain Shader:
// - White coral beach sand with wind ripples, micro-sparkle & dynamic wet swash band
// - Animated underwater seabed caustics
// - Triplanar volcanic basalt cliffs & eroded ridges
// - Multi-tone tropical rainforest canopy on mountain slopes
// - 2-Cascade PCF soft directional shadows + Hillaire sky IBL & aerial perspective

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
  out.clipPlane = select(1.0, wp.y + 0.25, useRefl);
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

// ---------------------------------------------------------------------------
// Shared Atmosphere, Shadow & Procedural Helpers
// ---------------------------------------------------------------------------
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

fn sampleShadowCascade(worldPos: vec3<f32>, worldNormal: vec3<f32>, cascade: i32, bias: f32) -> f32 {
  var vp = frame.shadowViewProj0;
  if (cascade == 1) {
    vp = frame.shadowViewProj1;
  }
  let offsetPos = worldPos + worldNormal * select(0.08, 0.65, cascade == 1);
  let clip = vp * vec4<f32>(offsetPos, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let depth = ndc.z;

  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || depth <= 0.0 || depth >= 1.0) {
    return 1.0;
  }

  let texel = 1.0 / 2048.0;
  let spread = select(1.4, 2.0, cascade == 1) * texel;
  let offsets = array<vec2<f32>, 9>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(0.85, 0.25),
    vec2<f32>(-0.85, -0.25),
    vec2<f32>(-0.25, 0.85),
    vec2<f32>(0.25, -0.85),
    vec2<f32>(0.62, 0.62),
    vec2<f32>(-0.62, 0.62),
    vec2<f32>(0.62, -0.62),
    vec2<f32>(-0.62, -0.62)
  );
  var sum = 0.0;
  for (var i = 0; i < 9; i++) {
    sum += textureSampleCompareLevel(
      shadowMapArray,
      shadowSampler,
      uv + offsets[i] * spread,
      cascade,
      depth - bias
    );
  }
  return sum / 9.0;
}

fn evalCsmShadow(worldPos: vec3<f32>, worldNormal: vec3<f32>, camDist: f32) -> f32 {
  let s0 = sampleShadowCascade(worldPos, worldNormal, 0, frame.terrainBounds.w);
  let s1 = sampleShadowCascade(worldPos, worldNormal, 1, frame.terrainBounds.w * 2.2);
  let blend = smoothstep(32.0, 44.0, camDist);
  return mix(s0, s1, blend);
}

// Dual-layer animated underwater sunlight caustics on submerged coral sand
fn evalCaustics(xz: vec2<f32>, timeSec: f32) -> f32 {
  let p1 = xz * 0.85 + vec2<f32>(timeSec * 0.32, -timeSec * 0.24);
  let p2 = xz * 1.18 + vec2<f32>(-timeSec * 0.27, timeSec * 0.35);
  let w1 = sin(p1.x * 2.1 + sin(p1.y * 1.9 + timeSec * 0.8)) * cos(p1.y * 2.3 - cos(p1.x * 1.7));
  let w2 = sin(p2.x * 2.4 - cos(p2.y * 2.2 - timeSec * 0.9)) * cos(p2.y * 1.8 + sin(p2.x * 2.5));
  let c = abs(w1 + w2) * 0.5;
  return pow(clamp(1.0 - c * 1.35, 0.0, 1.0), 4.5);
}

// Triplanar volcanic rock sampling to eliminate UV stretching on steep cliffs
fn sampleRockTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32) -> vec4<f32> {
  var w = pow(abs(n), vec3<f32>(4.0));
  w /= max(0.001, w.x + w.y + w.z);
  let sx = textureSample(rockPbrTex, repeatSampler, wp.zy * scale);
  let sy = textureSample(rockPbrTex, repeatSampler, wp.xz * scale);
  let sz = textureSample(rockPbrTex, repeatSampler, wp.xy * scale);
  return sx * w.x + sy * w.y + sz * w.z;
}

// GGX Microfacet PBR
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

fn fresnelSchlick(cosTheta: f32, f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

@fragment
fn fs_terrain(in: VsOut) -> @location(0) vec4<f32> {
  let wp = in.worldPos;
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);
  let timeSec = frame.cameraPosTime.w;
  let baseN = normalize(in.worldNormal);

  // Macro noise for natural non-repeating beach/rock/jungle transitions
  let macroN0 = noise2D(wp.xz * 0.032 + vec2<f32>(4.1, 2.7));
  let macroN1 = noise2D(wp.xz * 0.0085 - vec2<f32>(1.3, 6.2));
  let slope = 1.0 - baseN.y; // 0 = flat, 1 = vertical

  // -------------------------------------------------------------------------
  // 1. White Coral Beach Sand + Dynamic Wet Swash Zone
  // -------------------------------------------------------------------------
  let sandUv0 = wp.xz * 0.24;
  let sandUv1 = wp.xz * 0.065 + vec2<f32>(0.37, 0.19);
  let s0 = textureSample(sandPbrTex, repeatSampler, sandUv0);
  let s1 = textureSample(sandPbrTex, repeatSampler, sandUv1);

  // Warm luminous tropical coral white sand (never sterile clinical gray)
  var sandAlbedo = mix(
    vec3<f32>(0.76, 0.71, 0.61),
    vec3<f32>(0.88, 0.84, 0.74),
    s0.b * 0.55 + s1.b * 0.45
  );
  // Subtle organic drift/shell mottling near dune line
  sandAlbedo *= mix(0.92, 1.04, macroN0);

  // Animated shore wave swash envelope drives realistic dynamic sand wetness
  let swashPhase = sin(timeSec * 0.72 + wp.x * 0.065) * 0.5 + 0.5;
  let swashSecondary = sin(timeSec * 1.15 - wp.x * 0.11 + 1.3) * 0.5 + 0.5;
  let maxWashHeight = 0.42 + 0.24 * swashPhase + 0.09 * swashSecondary;

  // Glossy mirror-wet swash zone (0..maxWashHeight) + damp capillary fringe up to +0.55m
  let wetMirror = 1.0 - smoothstep(maxWashHeight - 0.10, maxWashHeight + 0.16, wp.y);
  let dampCapillary = 1.0 - smoothstep(maxWashHeight, maxWashHeight + 0.58 + macroN0 * 0.25, wp.y);

  // Wet coral sand darkens dramatically via internal water-film light trapping
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.48, 0.45, 0.41), dampCapillary * 0.82);
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.78, 0.77, 0.75), wetMirror * 0.55);

  let sandRoughness = mix(0.84, 0.075, wetMirror) - dampCapillary * 0.18 * (1.0 - wetMirror);

  // Perturb sand normal with wind ripples (smoothed out inside the glassy wet swash film)
  let rippleStrength = mix(0.28, 0.035, wetMirror) * (1.0 - smoothstep(35.0, 140.0, camDist));
  let sandTn = vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * rippleStrength;
  let sandN = normalize(vec3<f32>(baseN.x + sandTn.x, baseN.y, baseN.z + sandTn.y));

  // -------------------------------------------------------------------------
  // 2. Triplanar Volcanic Basalt / Granite Cliffs & Eroded Ridges
  // -------------------------------------------------------------------------
  let rockClose = sampleRockTriplanar(wp, baseN, 0.14);
  let rockFar = sampleRockTriplanar(wp, baseN, 0.018);
  let rockH = mix(rockClose.r, rockFar.r, smoothstep(25.0, 260.0, camDist));
  let rockCrack = mix(rockClose.g, rockFar.g, smoothstep(25.0, 260.0, camDist));
  let rockRoughBase = mix(rockClose.b, rockFar.b, smoothstep(25.0, 260.0, camDist));

  // Dark Hawaiian/Tahitian volcanic basalt with warm weathered mineral veins
  var rockAlbedo = mix(
    vec3<f32>(0.065, 0.062, 0.060),
    vec3<f32>(0.21, 0.19, 0.17),
    rockH * 0.72 + macroN1 * 0.28
  );
  rockAlbedo *= 0.55 + 0.45 * rockCrack;
  // Darken & gloss rocky headlands near the ocean splash zone
  let rockWet = 1.0 - smoothstep(0.15, 1.55 + macroN0 * 0.4, wp.y);
  rockAlbedo *= mix(1.0, 0.42, rockWet);
  let rockRoughness = mix(rockRoughBase, 0.14, rockWet);

  // Derivative-based rock micro-normal detail
  let rockBump = (rockClose.r - 0.5) * 0.42 * (1.0 - smoothstep(80.0, 500.0, camDist));
  let rockN = normalize(baseN + vec3<f32>(rockBump, 0.0, (rockFar.r - 0.5) * 0.28));

  // -------------------------------------------------------------------------
  // 3. Lush Tropical Mountain Jungle Canopy
  // -------------------------------------------------------------------------
  let canopyClump = noise2D(wp.xz * 0.18 + vec2<f32>(macroN0 * 2.0, macroN1 * 2.0));
  let canopyMicro = noise2D(wp.xz * 0.65);
  var jungleAlbedo = mix(
    vec3<f32>(0.028, 0.095, 0.022),
    vec3<f32>(0.095, 0.215, 0.040),
    canopyClump * 0.65 + canopyMicro * 0.35
  );
  // Warmer sunlit tropical palm/fern canopy highlights on ridges, deeper emerald in gullies
  jungleAlbedo = mix(jungleAlbedo * 0.65, jungleAlbedo * vec3<f32>(1.18, 1.12, 0.92), in.cavity);
  let jungleRoughness = 0.76 - canopyMicro * 0.14;
  let jungleN = normalize(
    baseN + vec3<f32>((canopyClump - 0.5) * 0.35, 0.0, (canopyMicro - 0.5) * 0.35)
  );

  // -------------------------------------------------------------------------
  // 4. Biome Blending (Sand -> Volcanic Rock Cliffs -> Mountain Rainforest)
  // -------------------------------------------------------------------------
  // Beach sand covers low elevation gentle slopes & underwater lagoon floor
  let rockOnSlope = smoothstep(0.18, 0.42, slope + (macroN0 - 0.5) * 0.08);
  let highElevation = smoothstep(3.2, 11.5, wp.y + (macroN0 - 0.5) * 2.8);
  let headlandProximity = smoothstep(42.0, 72.0, abs(wp.x)) * smoothstep(-1.0, 2.2, wp.y);
  let nonSandMask = clamp(max(max(rockOnSlope, highElevation), headlandProximity * 0.85), 0.0, 1.0);

  // Jungle thrives on mountain slopes gentler than ~44 deg above beach height,
  // leaving dramatic bare dark basalt cliff faces on steep fluted knife ridges!
  let cliffMask = smoothstep(0.24, 0.48, slope + (macroN1 - 0.5) * 0.10);
  let jungleMask =
    nonSandMask *
    smoothstep(3.8, 12.0, wp.y + macroN0 * 3.0) *
    (1.0 - cliffMask) *
    smoothstep(0.12, 0.55, in.cavity + 0.35);

  var albedo = mix(sandAlbedo, rockAlbedo, nonSandMask);
  albedo = mix(albedo, jungleAlbedo, jungleMask);

  var roughness = mix(sandRoughness, rockRoughness, nonSandMask);
  roughness = mix(roughness, jungleRoughness, jungleMask);

  var N = normalize(mix(sandN, rockN, nonSandMask));
  N = normalize(mix(N, jungleN, jungleMask));

  let f0 = mix(vec3<f32>(0.032), vec3<f32>(0.042), wetMirror * (1.0 - nonSandMask));

  // -------------------------------------------------------------------------
  // 5. Physically-Based Lighting (Sun + Moon + Sky IBL + CSM Shadows)
  // -------------------------------------------------------------------------
  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;

  let shadow = evalCsmShadow(wp, baseN, camDist);

  // Direct sunlight BRDF
  let ndv = max(0.001, dot(N, V));
  var direct = vec3<f32>(0.0);

  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let ndh = max(0.0, dot(N, H));
      let vdh = max(0.0, dot(V, H));
      let D = ggxDistribution(ndh, max(0.04, roughness));
      let G = smithGeometry(ndv, ndl, max(0.04, roughness));
      let F = fresnelSchlick(vdh, f0);
      let spec = (D * G * F) / max(0.001, 4.0 * ndv * ndl);
      let kd = (vec3<f32>(1.0) - F);
      let sunShadow = select(shadow, 1.0, night > 0.5);
      direct += (kd * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * sunShadow;

      // View-dependent coral sand crystal micro-sparkle glints in direct sun!
      if (nonSandMask < 0.4 && wetMirror < 0.5 && camDist < 32.0) {
        let spUv = wp.xz * 2.8 + V.xz * 0.22;
        let sp = textureSampleLevel(sandPbrTex, repeatSampler, spUv, 0.0).a;
        let glint = smoothstep(0.62, 0.96, sp) * pow(ndh, 28.0) * (1.0 - nonSandMask) * (1.0 - wetMirror);
        let distAtten = 1.0 - smoothstep(4.0, 30.0, camDist);
        direct += frame.sunColorInt.rgb * sunInt * glint * distAtten * 2.2 * sunShadow;
      }
    }
  }

  // Direct moonlight BRDF at night
  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let ndh = max(0.0, dot(N, H));
      let vdh = max(0.0, dot(V, H));
      let D = ggxDistribution(ndh, max(0.06, roughness));
      let G = smithGeometry(ndv, ndl, max(0.06, roughness));
      let F = fresnelSchlick(vdh, f0);
      let spec = (D * G * F) / max(0.001, 4.0 * ndv * ndl);
      let moonShadow = select(1.0, shadow, night > 0.5);
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.moonColorNight.rgb * moonInt * ndl * moonShadow;
    }
  }

  // Animated underwater caustics projected onto shallow submerged white sand
  if (wp.y < 0.05 && wp.y > -7.5 && sunInt > 0.05) {
    let caust = evalCaustics(wp.xz, timeSec);
    let depthFade = smoothstep(-7.5, -0.3, wp.y) * smoothstep(0.05, -0.06, wp.y);
    direct += albedo * frame.sunColorInt.rgb * sunInt * caust * depthFade * 0.72 * shadow;
  }

  // Hemispherical Sky IBL (sampled directly from live Hillaire Sky + Cloud Refl LUT)
  let skyUp = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyHoriz = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb;
  let skyIrrad = mix(skyHoriz, skyUp, clamp(N.y * 0.65 + 0.35, 0.0, 1.0));
  // Warm coral sand bounce light onto lower slopes & undersides
  let sandBounce = vec3<f32>(0.38, 0.34, 0.28) * (sunInt * 0.055 + 0.01);
  let diffuseIbl = albedo * (skyIrrad * 0.42 + sandBounce * (1.0 - clamp(N.y, 0.0, 1.0))) * (0.48 + 0.52 * in.cavity);

  // Specular IBL reflection — dramatic mirror-like sky & sunset glow on wet sand!
  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.02, R.y), R.z));
  let envSpec = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb;
  let Fenv = fresnelSchlick(ndv, f0);
  let specIblWeight = pow(1.0 - roughness, 1.85);
  let specIbl = envSpec * Fenv * specIblWeight * mix(0.55, 1.25, wetMirror * (1.0 - nonSandMask));

  var color = direct + diffuseIbl + specIbl;

  // -------------------------------------------------------------------------
  // 6. Physically-Based Tropical Aerial Perspective (Distant Mountain Haze)
  // -------------------------------------------------------------------------
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(
    skyViewLut,
    clampSampler,
    dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.6 + 0.03), viewDir.z))),
    0.0
  ).rgb;
  // Tropical marine boundary layer haze concentrates near sea level & fades cleanly with altitude
  let altScale = exp(-max(0.0, wp.y) * 0.0024);
  let fogDensity = mix(0.00072, 0.00105, frame.exposureParams.y) * (0.55 + 0.45 * altScale);
  let fogFactor = clamp(1.0 - exp(-camDist * fogDensity), 0.0, 0.88);
  // Subtle warm sun forward-scattering veil in the haze
  let sunFwd = pow(max(0.0, dot(viewDir, sunDir)), 6.0) * smoothstep(-0.04, 0.15, sunDir.y);
  let inScatter = hazeSky + frame.sunColorInt.rgb * sunFwd * 0.25;
  color = mix(color, inScatter, fogFactor);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
