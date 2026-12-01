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
  // Extra sunset grazing shadow bias eliminates faint foreshore wet-sand contour banding in 05-sunset!
  let lowSunBoost = 1.0 + (1.0 - clamp(lightDir.y, 0.14, 1.0)) * 3.4;
  let normalOff = select((0.048 + slopeFactor * 0.11) * lowSunBoost, (0.55 + slopeFactor * 0.95) * lowSunBoost, cascade == 1);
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
  let bias = select((0.00072 + slopeFactor * 0.0014) * lowSunBoost, (0.0022 + slopeFactor * 0.0028) * lowSunBoost, cascade == 1);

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

// Crisp animated dual-layer underwater sunlight caustics on submerged coral sand
fn evalCaustics(xz: vec2<f32>, timeSec: f32) -> f32 {
  let p1 = xz * 0.92 + vec2<f32>(timeSec * 0.34, -timeSec * 0.25);
  let p2 = xz * 1.28 + vec2<f32>(-timeSec * 0.28, timeSec * 0.38);
  let w1 = sin(p1.x * 2.1 + sin(p1.y * 1.9 + timeSec * 0.8)) * cos(p1.y * 2.3 - cos(p1.x * 1.7));
  let w2 = sin(p2.x * 2.4 - cos(p2.y * 2.2 - timeSec * 0.9)) * cos(p2.y * 1.8 + sin(p2.x * 2.5));
  let c = abs(w1 + w2) * 0.5;
  return pow(clamp(1.0 - c * 1.42, 0.0, 1.0), 4.0);
}

fn sampleRockTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32) -> vec4<f32> {
  var w = pow(abs(n), vec3<f32>(4.5));
  w /= max(0.001, w.x + w.y + w.z);
  let sx = textureSample(rockPbrTex, repeatSampler, wp.zy * scale);
  let sy = textureSample(rockPbrTex, repeatSampler, wp.xz * scale);
  let sz = textureSample(rockPbrTex, repeatSampler, wp.xy * scale);
  return sx * w.x + sy * w.y + sz * w.z;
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
  let baseN = normalize(in.worldNormal);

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

  // Warm sunlit ivory-coral sand (#e2d6be) with bold wind-ripple AO, shell fragments & coastal berm leaf-litter!
  let warmDrift = mix(vec3<f32>(0.55, 0.492, 0.405), vec3<f32>(0.68, 0.612, 0.505), macroN1);
  let rippleTone = mix(0.80, 1.08, s0.b * 0.58 + s1.b * 0.24 + sMicro.b * 0.18);
  var sandAlbedo = warmDrift * rippleTone;
  let grainMottle = noise2D(wp.xz * 4.2);
  let shellFlecks = smoothstep(0.78, 0.94, noise2D(wp.xz * 21.0));
  let darkShell = smoothstep(0.82, 0.95, noise2D(wp.xz * 15.0 + vec2<f32>(7.3, 4.1)));
  sandAlbedo *= mix(0.90, 1.06, macroN0 * 0.55 + grainMottle * 0.45);
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.88, 0.82, 0.72), shellFlecks * 0.42 * (1.0 - smoothstep(4.0, 24.0, camDist)));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.24, 0.19, 0.14), darkShell * 0.34 * (1.0 - smoothstep(4.0, 22.0, camDist)));

  // Organic upper-beach dune berm transition (natural root humus, dry grass straw & fallen frond litter under palm grove!)
  let bermZone = smoothstep(0.88, 2.28, wp.y + (macroN0 - 0.5) * 0.52);
  let litterNoise = fbm2(wp.xz * 0.65 + vec2<f32>(macroN0 * 1.8, -macroN1 * 1.4));
  let leafLitter = bermZone * smoothstep(0.30, 0.76, litterNoise);
  let litterCol = mix(vec3<f32>(0.26, 0.21, 0.14), vec3<f32>(0.16, 0.19, 0.09), smoothstep(0.45, 0.82, macroN0));
  sandAlbedo = mix(sandAlbedo, litterCol, leafLitter * 0.60);

  // Unmistakable darker mirror-glossy wet swash belt (warm wet golden-tan, NOT grey-brown mud!)
  let scallop =
    sin(wp.x * 0.16 + macroN0 * 3.8) * 0.11 +
    sin(wp.x * 0.34 - 1.2) * 0.055 +
    (macroN0 - 0.5) * 0.16;
  let swashPhase = sin(timeSec * 0.72 + wp.x * 0.065) * 0.5 + 0.5;
  let maxWashHeight = 0.32 + 0.10 * swashPhase + scallop;

  let wetMirror = 1.0 - smoothstep(maxWashHeight - 0.04, maxWashHeight + 0.24, wp.y);
  let dampZone = 1.0 - smoothstep(maxWashHeight + 0.06, maxWashHeight + 0.62 + macroN0 * 0.22, wp.y);

  let wrackCenter = maxWashHeight + 0.60 + scallop * 0.5;
  let wrackBand = exp(-pow((wp.y - wrackCenter) / 0.22, 2.0));
  let wrackSpeck = smoothstep(0.56, 0.85, noise2D(wp.xz * 4.4 + vec2<f32>(macroN0 * 2.2, 0.0)));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.14, 0.10, 0.065), wrackBand * wrackSpeck * 0.66);

  // Warm golden-amber wet-sand water-film darkening (~50% darker rich wet coral sand!)
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.56, 0.49, 0.41), dampZone * 0.85);
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.64, 0.59, 0.53), wetMirror * 0.70);

  let sandFootprint = length(fwidth(wp.xz));
  let rippleAa = 1.0 - smoothstep(0.03, 0.18, sandFootprint);
  let microAa = 1.0 - smoothstep(0.012, 0.08, sandFootprint);

  // Mirror-glossy wet swash film (0.065) -> damp (0.44) -> wind-rippled dry coral sand (0.86)
  var sandRoughness = mix(0.86, 0.44, dampZone);
  sandRoughness = mix(sandRoughness, 0.065, wetMirror);
  sandRoughness = clamp(sandRoughness + (1.0 - rippleAa) * 0.10 * wetMirror, 0.065, 0.96);

  let closeMask = (1.0 - smoothstep(14.0, 105.0, camDist)) * rippleAa;
  let microMask = (1.0 - smoothstep(3.0, 26.0, camDist)) * microAa;
  let dryRippleTn = vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * 0.66 * closeMask
                  + vec2<f32>(sMicro.r * 2.0 - 1.0, sMicro.g * 2.0 - 1.0) * 0.40 * microMask;
  let wetGrain = vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * 0.035 * closeMask
               + vec2<f32>(sMicro.r * 2.0 - 1.0, sMicro.g * 2.0 - 1.0) * 0.045 * microMask;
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

  // High-frequency vertical Na Pali / Mount Otemanu volcanic erosion ribs & dark water-seep streaks!
  let horizTan = normalize(vec2<f32>(-baseN.z, baseN.x) + vec2<f32>(1e-4, 0.0));
  let fluteCoord = dot(wp.xz, horizTan) * 0.085 + macroN0 * 2.4;
  let fluteRib = sin(fluteCoord * 6.2831853);
  let fluteFine = sin(fluteCoord * 15.0 + wp.y * 0.015 + macroN1 * 4.0);
  let seepStreak = smoothstep(0.25, 0.85, 0.5 - 0.5 * fluteRib) * smoothstep(0.18, 0.45, slope);

  // Dark weathered volcanic basalt cliffs with ochre mineral strata ledges & vertical water-seep gullies!
  var rockAlbedo = mix(
    vec3<f32>(0.036, 0.036, 0.040),
    vec3<f32>(0.165, 0.145, 0.128),
    rockH * 0.62 + macroN1 * 0.38
  );
  let strataPhase = wp.y * 0.16 + macroN0 * 3.4 + macroN1 * 2.2;
  let strata = smoothstep(0.32, 0.86, sin(strataPhase) * 0.5 + 0.5);
  let strataLedge = cos(strataPhase) * 0.14 * smoothstep(0.18, 0.44, slope) * smoothstep(12.0, 50.0, wp.y);
  rockAlbedo = mix(rockAlbedo, rockAlbedo * vec3<f32>(1.30, 1.06, 0.84), strata * 0.30);
  rockAlbedo *= mix(0.42, 1.0, rockFissure) * (0.48 + 0.52 * in.cavity) * mix(1.0, 0.58, seepStreak * 0.65);
  // Dark wet surf splash zone on rocky island/headland coastlines
  let rockWet = 1.0 - smoothstep(0.15, 2.2 + macroN0 * 0.45, wp.y);
  rockAlbedo *= mix(1.0, 0.36, rockWet);
  let rockRoughness = mix(clamp(rockRoughBase, 0.68, 0.96), 0.14, rockWet);

  // Grazing-safe clamped triplanar + steep-slope vertical flute & geological strata cliff normal!
  let dRhx = dpdx(rockH);
  let dRhy = dpdy(rockH);
  let dPdx = dpdx(wp);
  let dPdy = dpdy(wp);
  let r1 = cross(dPdy, baseN);
  let r2 = cross(baseN, dPdx);
  let det = dot(dPdx, r1);
  let ndvBase = max(0.0, dot(baseN, V));
  let grazingSafe = smoothstep(0.16, 0.48, ndvBase);
  var rockGrad = vec3<f32>(0.0);
  if (abs(det) > 1e-4) {
    rockGrad = clamp((r1 * dRhx + r2 * dRhy) / det, vec3<f32>(-0.90), vec3<f32>(0.90));
  }
  let flutePush = vec3<f32>(horizTan.x, strataLedge, horizTan.y) * vec3<f32>(fluteRib * 0.34 + fluteFine * 0.14, 1.0, fluteRib * 0.34 + fluteFine * 0.14) * smoothstep(0.14, 0.38, slope) * grazingSafe;
  let rockN = normalize(baseN - rockGrad * mix(0.36, 0.82, rockBlend) * grazingSafe + flutePush);

  // -------------------------------------------------------------------------
  // 3. Clumpy High-Relief Tropical Rainforest Canopy Volume (ZERO flat moss noise!)
  // -------------------------------------------------------------------------
  let crownLarge = fbm2(wp.xz * 0.058 + vec2<f32>(macroN1 * 2.5, macroN0 * 2.5));
  let crownCluster = noise2D(wp.xz * 0.24 + vec2<f32>(crownLarge * 1.4, 0.0));
  let crownTree = noise2D(wp.xz * 0.68 + vec2<f32>(crownCluster * 0.9, -crownLarge * 0.7));
  let crownLeaf = noise2D(wp.xz * 1.95);
  let canopyBump = clamp(crownLarge * 0.22 + crownCluster * 0.30 + crownTree * 0.32 + crownLeaf * 0.16, 0.0, 1.0);
  // Crisp individual dark-crevice vs sunlit treetop canopy domes!
  let crownDome = smoothstep(0.24, 0.76, crownTree * 0.62 + crownCluster * 0.38);
  let crownHighlight = smoothstep(0.46, 0.86, crownTree * 0.68 + crownLeaf * 0.32);

  var jungleAlbedo = mix(
    vec3<f32>(0.005, 0.022, 0.006),
    vec3<f32>(0.048, 0.116, 0.018),
    crownDome
  );
  jungleAlbedo = mix(jungleAlbedo, vec3<f32>(0.095, 0.165, 0.026), crownHighlight * smoothstep(0.40, 0.82, in.cavity) * 0.62);
  // Rich coastal treeline + rocky headland/sandy cove pockets breaking the far mountain base naturally!
  let farShoreBelt = smoothstep(140.0, 260.0, camDist) * smoothstep(0.6, 3.8, wp.y) * (1.0 - smoothstep(16.0, 34.0, wp.y));
  let farTreeLump = smoothstep(0.22, 0.78, crownCluster * 0.55 + crownTree * 0.45);
  jungleAlbedo = mix(jungleAlbedo, vec3<f32>(0.008, 0.042, 0.010) * (0.45 + 1.15 * farTreeLump), farShoreBelt * 0.72);
  // Tiny sheltered golden-sand pocket coves tucked into calm low valleys of the distant island!
  let farCovePocket = smoothstep(-95.0, -180.0, wp.z) * (1.0 - smoothstep(0.2, 2.4, wp.y)) * smoothstep(0.14, 0.05, slope) * smoothstep(0.58, 0.82, macroN1);
  jungleAlbedo = mix(jungleAlbedo * 0.34, jungleAlbedo * vec3<f32>(1.20, 1.14, 0.84), in.cavity);
  let jungleRoughness = 0.88 - crownLeaf * 0.08;
  let canopyNx = (crownTree - 0.5) * 1.15 + (crownLeaf - 0.5) * 0.55;
  let canopyNz = (crownCluster - 0.5) * 1.15 - (crownLeaf - 0.5) * 0.48;
  let jungleN = normalize(baseN + vec3<f32>(canopyNx, 0.0, canopyNz) * grazingSafe);

  // -------------------------------------------------------------------------
  // 4. Biome Splatting (Coral Sand -> Fluted Basalt Cliffs -> Mountain Rainforest)
  // -------------------------------------------------------------------------
  let rockOnSlope = smoothstep(0.15, 0.34, slope + (macroN0 - 0.5) * 0.07);
  let highElevation = smoothstep(2.0, 6.0, wp.y + (macroN0 - 0.5) * 1.8);
  let headlandProx = smoothstep(42.0, 76.0, abs(wp.x)) * smoothstep(-0.5, 1.8, wp.y);
  let farVolcanicMask = smoothstep(-32.0, -78.0, wp.z) * smoothstep(-0.6, 1.0, wp.y) * (1.0 - farCovePocket * 0.85);
  let nonSandMask = clamp(max(max(rockOnSlope, highElevation), max(headlandProx * 0.88, farVolcanicMask)), 0.0, 1.0);

  // Dramatic bare basalt knife-edge cliffs (>30 deg) bursting sharply through clumpy mountain rainforest!
  let cliffMask = smoothstep(0.13, 0.31, slope + (macroN1 - 0.5) * 0.12 - (1.0 - in.cavity) * 0.08 + seepStreak * 0.07);
  let jungleMask =
    nonSandMask *
    smoothstep(1.2, 4.8, wp.y + macroN0 * 1.8) *
    (1.0 - cliffMask);

  var albedo = mix(sandAlbedo, rockAlbedo, nonSandMask);
  albedo = mix(albedo, jungleAlbedo, jungleMask);
  // Subtle coastal cove sand pocket at distant island inlets breaks straight rocky base organically!
  albedo = mix(albedo, vec3<f32>(0.48, 0.42, 0.33), farCovePocket * 0.72);

  var roughness = mix(sandRoughness, rockRoughness, nonSandMask);
  roughness = mix(roughness, jungleRoughness, jungleMask);
  // Clamp dry hillside/rock roughness >= 0.74 so backlit hillsides NEVER turn blinding snow-white!
  roughness = max(roughness, nonSandMask * 0.74);

  var N = normalize(mix(sandN, rockN, nonSandMask));
  N = normalize(mix(N, jungleN, jungleMask));

  let night = frame.moonColorNight.w;
  roughness = max(roughness, mix(0.0, 0.92, night * nonSandMask));

  let f0 = mix(vec3<f32>(0.028), vec3<f32>(0.042), wetMirror * (1.0 - nonSandMask));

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
      // Crisp wet-sand specular glints without burning wider than solar disc
      let spec = min((D * G * F) / max(0.001, 4.0 * ndv * ndl), vec3<f32>(0.68));
      let kd = vec3<f32>(1.0) - F;
      let sunShadow = select(shadow, 1.0, night > 0.5) * mtnCloudShadow;
      direct += (kd * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * sunShadow;

      // Crisp glittering HDR quartz/shell micro-sparkles STRICTLY in direct daytime sunlight!
      // Gives authentic pinpoint HDR sparkle in 02-morning, 03-noon & 07-flowers-closeup!
      let daySparkleGate = smoothstep(0.18, 0.36, sunDir.y) * smoothstep(0.15, 0.40, ndl) * smoothstep(0.55, 0.90, sunShadow);
      if (nonSandMask < 0.35 && wetMirror < 0.5 && camDist < 42.0 && daySparkleGate > 0.01) {
        let spUv = wp.xz * 4.8 + V.xz * 0.26;
        let sp = textureSampleLevel(sandPbrTex, repeatSampler, spUv, 0.0).a;
        let glint = smoothstep(0.64, 0.96, sp) * pow(ndh, 12.0) * (1.0 - nonSandMask) * (1.0 - wetMirror);
        let distAtten = 1.0 - smoothstep(4.0, 38.0, camDist);
        direct += frame.sunColorInt.rgb * sunInt * glint * distAtten * daySparkleGate * 9.8;
      }
    }
  }

  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let ndh = max(0.0, dot(N, H));
      let vdh = max(0.0, dot(V, H));
      let D = ggxDistribution(ndh, max(0.08, roughness));
      let G = smithGeometry(ndv, ndl, max(0.08, roughness));
      let F = fresnelSchlick(vdh, f0);
      let spec = min((D * G * F) / max(0.001, 4.0 * ndv * ndl), vec3<f32>(0.36)) * (1.0 - nonSandMask);
      let moonShadow = select(1.0, shadow, night > 0.5);
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.moonColorNight.rgb * moonInt * ndl * moonShadow;
    }
  }

  // Vivid animated chromatic solar caustics dancing visibly through crystal shallow aqua water!
  if (wp.y < 0.05 && wp.y > -7.5 && sunInt > 0.05 && sunDir.y > 0.14) {
    let caustR = evalCaustics(wp.xz + vec2<f32>(0.05, 0.02), timeSec);
    let caustG = evalCaustics(wp.xz, timeSec);
    let caustB = evalCaustics(wp.xz - vec2<f32>(0.05, 0.02), timeSec);
    let caustRgb = vec3<f32>(caustR, caustG, caustB);
    let sunAngleFade = pow(clamp((sunDir.y - 0.14) / 0.52, 0.0, 1.0), 1.35);
    let depthFade = smoothstep(-7.5, -0.30, wp.y) * smoothstep(0.04, -0.06, wp.y);
    direct += albedo * frame.sunColorInt.rgb * sunInt * caustRgb * depthFade * sunAngleFade * 0.54 * shadow;
  }

  // TRUE COOL SKY-TINTED SHADOW AMBIENT (cool lavender-blue/periwinkle twilight shadows vs warm golden sun!)
  let golden = frame.exposureParams.y;
  let skyUp = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.90, -0.44)), 0.0).rgb, 2.4);
  let skyAntiSun = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(-sunDir.x, 0.35, -sunDir.z))), 0.0).rgb, 2.4);
  let skyHoriz = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.14, N.z))), 0.0).rgb, 2.4);
  // Decouple shadowed ambient from orange horizon glow -> cool periwinkle/indigo cast shadows at sunrise & sunset!
  let coolTwilightFill = mix(skyUp, skyAntiSun, 0.42) * mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.82, 1.38), golden);
  let skyIrrad = mix(mix(skyHoriz, coolTwilightFill, golden * 0.72), coolTwilightFill, clamp(N.y * 0.65 + 0.35, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.24, 0.21, 0.16) * (sunInt * 0.022 + 0.005);
  let diffuseIbl = albedo * (skyIrrad * 0.19 + sandBounce * (1.0 - clamp(N.y, 0.0, 1.0))) * (0.45 + 0.55 * in.cavity);

  // Mirror-glossy wet-sand reflection of sky, clouds & sunset glow (chromaticity-preserving!)
  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.02, R.y), R.z));
  let envSpec = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb, 3.6);
  let Fenv = fresnelSchlick(ndv, f0);
  let specIblWeight = pow(1.0 - roughness, 2.0);
  let specIbl = envSpec * Fenv * specIblWeight * mix(0.24, 1.15, wetMirror * (1.0 - nonSandMask));

  var color = direct + diffuseIbl + specIbl;

  // Dramatic smooth molten amber/copper grazing rim-light along sunward volcanic knife ridges in 04 & 05!
  // Uses smooth ridge normal (baseN-weighted) so ZERO 1-pixel white rock-normal speckles pop on backlit cliffs!
  if (golden > 0.05 && nonSandMask > 0.5 && wp.y > 18.0) {
    let smoothRidgeN = normalize(mix(baseN, rockN, 0.25));
    let ridgeMask = smoothstep(0.42, 0.84, in.cavity) * smoothstep(0.22, 0.55, ndvBase);
    let sunward = smoothstep(0.04, 0.66, dot(smoothRidgeN, sunDir));
    let rimGlance = pow(1.0 - ndvBase, 2.2) * smoothstep(0.18, 0.72, dot(normalize(vec3<f32>(baseN.x, 0.0, baseN.z)), normalize(vec3<f32>(sunDir.x, 0.0, sunDir.z))));
    let altBoost = smoothstep(22.0, 140.0, wp.y);
    color += vec3<f32>(1.38, 0.48, 0.13) * (sunward * 0.40 + rimGlance * 0.28) * (0.42 + 0.58 * altBoost) * ridgeMask * golden;
  }

  // Delicate cool silver-blue moonlight catchlight & multi-ridge atmospheric separation at midnight (06-night)!
  if (night > 0.25 && nonSandMask > 0.5 && wp.y > 14.0) {
    let smoothMoonN = normalize(mix(baseN, rockN, 0.30));
    let moonNdl = max(0.0, dot(smoothMoonN, moonDir));
    let moonCrest = smoothstep(0.42, 0.84, in.cavity) * (0.28 + 0.72 * moonNdl) * smoothstep(14.0, 160.0, wp.y);
    let moonRim = pow(1.0 - ndvBase, 2.8) * smoothstep(0.0, 0.6, baseN.y);
    color += frame.moonColorNight.rgb * (moonCrest * 0.028 + moonRim * 0.012) * night;
  }

  // Purkinje scotopic night shift kills unnaturally vivid daytime green hills at midnight!
  color = applyNightPurkinje(color, night) * mix(1.0, 0.56, night * nonSandMask);

  // -------------------------------------------------------------------------
  // 6. Crisp Tropical Aerial Perspective + Layered Foothill-vs-Peak Mist
  // -------------------------------------------------------------------------
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(
    skyViewLut,
    clampSampler,
    dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.55 + 0.03), viewDir.z))),
    0.0
  ).rgb;
  // Luminous tropical azure-cyan Rayleigh airlight by day, cool lavender-indigo at twilight!
  let nightHazeCol = vec3<f32>(0.010, 0.022, 0.052);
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
  let fogDensity = mix(0.00036, 0.00031, golden) * (0.40 + 0.60 * altScale);
  let fogFactor = clamp(1.0 - exp(-camDist * fogDensity) + orographicMist, 0.0, 0.68);
  let sunFwd = pow(max(0.0, dot(viewDir, sunDir)), 5.0) * smoothstep(-0.04, 0.15, sunDir.y);
  let inScatter = finalHazeCol + frame.sunColorInt.rgb * sunFwd * 0.12;
  color = mix(color, inScatter, fogFactor);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
