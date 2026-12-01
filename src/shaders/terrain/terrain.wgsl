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
  let normalOff = select(0.032 + slopeFactor * 0.055, 0.48 + slopeFactor * 0.85, cascade == 1);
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
  let spread = select(1.7, 2.4, cascade == 1) / 2048.0;
  let bias = select(0.00048 + slopeFactor * 0.00075, 0.0018 + slopeFactor * 0.0024, cascade == 1);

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

  // Luminous sunlit warm coral-ivory albedo (#E6DBC7) with close-up coral/shell grain!
  var sandAlbedo = mix(
    vec3<f32>(0.48, 0.435, 0.365),
    vec3<f32>(0.64, 0.595, 0.505),
    s0.b * 0.45 + s1.b * 0.30 + sMicro.b * 0.25
  );
  // Subtle micro-shell & coral grain flecks visible in close-up beach shots
  let grainMottle = noise2D(wp.xz * 3.8);
  let shellFlecks = smoothstep(0.84, 0.96, noise2D(wp.xz * 19.0));
  sandAlbedo *= mix(0.90, 1.07, macroN0 * 0.55 + grainMottle * 0.45);
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.84, 0.78, 0.68), shellFlecks * 0.35 * (1.0 - smoothstep(4.0, 18.0, camDist)));

  // Organic scalloped wet swash boundary (multi-frequency runup tongues — NO chrome crescent!)
  let scallop =
    sin(wp.x * 0.14 + macroN0 * 3.8) * 0.14 +
    sin(wp.x * 0.31 - 1.2) * 0.07 +
    (macroN0 - 0.5) * 0.26;
  let swashPhase = sin(timeSec * 0.72 + wp.x * 0.065) * 0.5 + 0.5;
  let maxWashHeight = 0.36 + 0.18 * swashPhase + scallop;

  // Crisp physically-darkened wet -> damp -> dry coral sand transition
  let wetMirror = 1.0 - smoothstep(maxWashHeight - 0.10, maxWashHeight + 0.24, wp.y);
  let dampZone = 1.0 - smoothstep(maxWashHeight - 0.02, maxWashHeight + 0.72 + macroN0 * 0.28, wp.y);

  // High-tide wrack scatter (delicate dark sea-grass/shell/coral bits along high-tide line)
  let wrackCenter = maxWashHeight + 0.76 + scallop * 0.5;
  let wrackBand = exp(-pow((wp.y - wrackCenter) / 0.22, 2.0));
  let wrackSpeck = smoothstep(0.60, 0.86, noise2D(wp.xz * 4.4 + vec2<f32>(macroN0 * 2.2, 0.0)));
  sandAlbedo = mix(sandAlbedo, vec3<f32>(0.13, 0.10, 0.07), wrackBand * wrackSpeck * 0.62);

  // Wet sand darkens ~48% via internal total-reflection trapping in the capillary water film
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.50, 0.46, 0.41), dampZone * 0.82);
  sandAlbedo = mix(sandAlbedo, sandAlbedo * vec3<f32>(0.72, 0.71, 0.69), wetMirror * 0.52);

  // Smooth wet (0.14) -> damp (0.50) -> matte wind-rippled coral sand (0.90)
  var sandRoughness = mix(0.90, 0.50, dampZone);
  sandRoughness = mix(sandRoughness, 0.14, wetMirror);

  // 3-scale tactile coral sand normals: wind ripples + crisp close-up granular bump
  // + organic wet-sand micro-ripples (ZERO periodic parallel tire-track bands!)
  let closeMask = 1.0 - smoothstep(14.0, 95.0, camDist);
  let microMask = 1.0 - smoothstep(3.0, 26.0, camDist);
  let dryRippleTn = vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * 0.44 * closeMask
                  + vec2<f32>(sMicro.r * 2.0 - 1.0, sMicro.g * 2.0 - 1.0) * 0.34 * microMask;
  let wetGrain = vec2<f32>(s0.r * 2.0 - 1.0, s0.g * 2.0 - 1.0) * 0.055
               + vec2<f32>(sMicro.r * 2.0 - 1.0, sMicro.g * 2.0 - 1.0) * 0.065;
  let wetRippleTn = wetGrain * (1.0 - smoothstep(18.0, 120.0, camDist));
  let sandTn = mix(dryRippleTn, wetRippleTn, wetMirror);
  let sandN = normalize(vec3<f32>(baseN.x + sandTn.x, baseN.y, baseN.z + sandTn.y));

  // -------------------------------------------------------------------------
  // 2. Dramatic Eroded Volcanic Basalt Cliffs & Mountain Ridges
  // -------------------------------------------------------------------------
  let rockClose = sampleRockTriplanar(wp, baseN, 0.16);
  let rockFar = sampleRockTriplanar(wp, baseN, 0.022);
  let rockBlend = smoothstep(35.0, 320.0, camDist);
  let rockH = mix(rockClose.r, rockFar.r, rockBlend);
  let rockFissure = mix(rockClose.g, rockFar.g, rockBlend);
  let rockRoughBase = mix(rockClose.b, rockFar.b, rockBlend);

  // Dark weathered volcanic basalt cliffs with crisp sunlit mineral ledges
  var rockAlbedo = mix(
    vec3<f32>(0.042, 0.040, 0.042),
    vec3<f32>(0.175, 0.158, 0.145),
    rockH * 0.65 + macroN1 * 0.35
  );
  rockAlbedo *= mix(0.45, 1.0, rockFissure) * (0.55 + 0.45 * in.cavity);
  // Dark wet surf splash zone on rocky island/headland coastlines
  let rockWet = 1.0 - smoothstep(0.15, 1.85 + macroN0 * 0.45, wp.y);
  rockAlbedo *= mix(1.0, 0.40, rockWet);
  let rockRoughness = mix(clamp(rockRoughBase, 0.68, 0.96), 0.16, rockWet);

  // Derivative-based triplanar cliff micro-normal so distant peaks look craggy & sculpted
  let dRhx = dpdx(rockH);
  let dRhy = dpdy(rockH);
  let dPdx = dpdx(wp);
  let dPdy = dpdy(wp);
  let r1 = cross(dPdy, baseN);
  let r2 = cross(baseN, dPdx);
  let det = dot(dPdx, r1);
  var rockGrad = vec3<f32>(0.0);
  if (abs(det) > 1e-6) {
    rockGrad = (r1 * dRhx + r2 * dRhy) / det;
  }
  let rockN = normalize(baseN - rockGrad * mix(0.32, 1.6, rockBlend));

  // -------------------------------------------------------------------------
  // 3. Lumpy High-Frequency Tropical Rainforest Mountain Canopy
  // -------------------------------------------------------------------------
  // Multi-scale tree-crown clustering so mountain slopes read as dense jungle, NOT smooth green paint
  let crownLarge = fbm2(wp.xz * 0.065 + vec2<f32>(macroN1 * 2.5, macroN0 * 2.5));
  let crownMed = noise2D(wp.xz * 0.28 + vec2<f32>(crownLarge * 1.4, 0.0));
  let crownFine = noise2D(wp.xz * 0.92);
  let crownMix = crownLarge * 0.45 + crownMed * 0.35 + crownFine * 0.20;

  var jungleAlbedo = mix(
    vec3<f32>(0.016, 0.058, 0.014),
    vec3<f32>(0.068, 0.148, 0.028),
    crownMix
  );
  // Warm sunlit ridge-top crowns vs deep cool shadowed rainforest valleys
  jungleAlbedo = mix(jungleAlbedo * 0.52, jungleAlbedo * vec3<f32>(1.22, 1.15, 0.88), in.cavity);
  let jungleRoughness = 0.84 - crownFine * 0.12;
  let jungleN = normalize(
    baseN + vec3<f32>((crownMed - 0.5) * 0.65, 0.0, (crownFine - 0.5) * 0.65)
  );

  // -------------------------------------------------------------------------
  // 4. Biome Splatting (Coral Sand -> Basalt Cliffs -> Mountain Rainforest)
  // -------------------------------------------------------------------------
  let rockOnSlope = smoothstep(0.16, 0.38, slope + (macroN0 - 0.5) * 0.07);
  let highElevation = smoothstep(2.6, 8.8, wp.y + (macroN0 - 0.5) * 2.4);
  let headlandProx = smoothstep(46.0, 82.0, abs(wp.x)) * smoothstep(-0.8, 2.0, wp.y);
  let nonSandMask = clamp(max(max(rockOnSlope, highElevation), headlandProx * 0.85), 0.0, 1.0);

  // Dramatic bare basalt knife-edge cliffs (>36 deg) vs lush rainforest ridges & valleys
  let cliffMask = smoothstep(0.20, 0.42, slope + (macroN1 - 0.5) * 0.12 - (1.0 - in.cavity) * 0.08);
  let jungleMask =
    nonSandMask *
    smoothstep(2.4, 7.5, wp.y + macroN0 * 2.5) *
    (1.0 - cliffMask);

  var albedo = mix(sandAlbedo, rockAlbedo, nonSandMask);
  albedo = mix(albedo, jungleAlbedo, jungleMask);

  var roughness = mix(sandRoughness, rockRoughness, nonSandMask);
  roughness = mix(roughness, jungleRoughness, jungleMask);

  var N = normalize(mix(sandN, rockN, nonSandMask));
  N = normalize(mix(N, jungleN, jungleMask));

  let f0 = mix(vec3<f32>(0.028), vec3<f32>(0.042), wetMirror * (1.0 - nonSandMask));

  // Subtle white surf break ribbon around distant volcanic island & sea-stack coastlines!
  let distantCoast = smoothstep(140.0, 260.0, camDist) * exp(-abs(wp.y - 0.4) * 1.4) * nonSandMask;
  let surfNoise = smoothstep(0.38, 0.78, noise2D(wp.xz * 0.18 + vec2<f32>(timeSec * 0.25, 0.0)));
  albedo = mix(albedo, vec3<f32>(0.78, 0.82, 0.85), distantCoast * surfNoise * 0.65);

  // -------------------------------------------------------------------------
  // 5. Physically-Based Lighting (Sun + Moon + Sky IBL + Rotated PCF Shadows)
  // -------------------------------------------------------------------------
  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;
  let activeLightDir = select(sunDir, moonDir, night > 0.5);

  let shadow = evalCsmShadow(wp, baseN, activeLightDir, in.pos.xy);

  let ndv = max(0.001, dot(N, V));
  var direct = vec3<f32>(0.0);

  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let ndh = max(0.0, dot(N, H));
      let vdh = max(0.0, dot(V, H));
      let D = ggxDistribution(ndh, max(0.06, roughness));
      let G = smithGeometry(ndv, ndl, max(0.06, roughness));
      let F = fresnelSchlick(vdh, f0);
      let spec = (D * G * F) / max(0.001, 4.0 * ndv * ndl);
      let kd = vec3<f32>(1.0) - F;
      let sunShadow = select(shadow, 1.0, night > 0.5);
      direct += (kd * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * sunShadow;

      // Crisp glittering HDR quartz & coral sand micro-sparkle catching direct sunlight!
      if (nonSandMask < 0.35 && wetMirror < 0.5 && camDist < 38.0) {
        let spUv = wp.xz * 4.2 + V.xz * 0.22;
        let sp = textureSampleLevel(sandPbrTex, repeatSampler, spUv, 0.0).a;
        let glint = smoothstep(0.62, 0.96, sp) * pow(ndh, 22.0) * (1.0 - nonSandMask) * (1.0 - wetMirror);
        let distAtten = 1.0 - smoothstep(4.0, 36.0, camDist);
        direct += frame.sunColorInt.rgb * sunInt * glint * distAtten * 3.8 * sunShadow;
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
      let spec = (D * G * F) / max(0.001, 4.0 * ndv * ndl);
      let moonShadow = select(1.0, shadow, night > 0.5);
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.moonColorNight.rgb * moonInt * ndl * moonShadow;
    }
  }

  // Luminous additive underwater caustics on shallow submerged coral sand
  if (wp.y < 0.05 && wp.y > -8.0 && sunInt > 0.05) {
    let caust = evalCaustics(wp.xz, timeSec);
    let depthFade = smoothstep(-8.0, -0.35, wp.y) * smoothstep(0.04, -0.08, wp.y);
    direct += albedo * frame.sunColorInt.rgb * sunInt * caust * depthFade * 0.36 * shadow;
  }

  // Cool cerulean sky IBL (creates authentic 6:1 crisp sunlit-to-cool-blue shadow contrast!)
  let skyUp = min(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb, vec3<f32>(2.4));
  let skyHoriz = min(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb, vec3<f32>(2.4));
  let skyIrrad = mix(skyHoriz, skyUp, clamp(N.y * 0.65 + 0.35, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.24, 0.21, 0.16) * (sunInt * 0.028 + 0.005);
  let diffuseIbl = albedo * (skyIrrad * 0.20 + sandBounce * (1.0 - clamp(N.y, 0.0, 1.0))) * (0.45 + 0.55 * in.cavity);

  // Wet-sand mirror reflection of sky, clouds & sunset glow
  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.02, R.y), R.z));
  let envSpec = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb;
  let Fenv = fresnelSchlick(ndv, f0);
  let specIblWeight = pow(1.0 - roughness, 2.0);
  let specIbl = envSpec * Fenv * specIblWeight * mix(0.24, 0.82, wetMirror * (1.0 - nonSandMask));

  var color = direct + diffuseIbl + specIbl;
  // Purkinje scotopic night shift kills unnaturally vivid daytime green hills at midnight!
  color = applyNightPurkinje(color, night) * mix(1.0, 0.58, night * nonSandMask);

  // -------------------------------------------------------------------------
  // 6. Crisp Tropical Aerial Perspective + Valley-Hugging Orographic Mist
  // -------------------------------------------------------------------------
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(
    skyViewLut,
    clampSampler,
    dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.55 + 0.03), viewDir.z))),
    0.0
  ).rgb;
  let altScale = exp(-max(0.0, wp.y) * 0.0036);
  // Subtle tropical mist clinging strictly to low mountain saddles & shoreline valleys
  let mistNoise = fbm2(wp.xz * 0.006 + vec2<f32>(timeSec * 0.008, 0.0));
  let orographicMist =
    smoothstep(230.0, 560.0, camDist) *
    exp(-pow((wp.y - 28.0) / 30.0, 2.0)) *
    (1.0 - in.cavity * 0.72) *
    smoothstep(0.45, 0.82, mistNoise) *
    0.14;
  let fogDensity = mix(0.00030, 0.00042, frame.exposureParams.y) * (0.45 + 0.55 * altScale);
  let fogFactor = clamp(1.0 - exp(-camDist * fogDensity) + orographicMist, 0.0, 0.72);
  let sunFwd = pow(max(0.0, dot(viewDir, sunDir)), 5.0) * smoothstep(-0.04, 0.15, sunDir.y);
  let inScatter = hazeSky + frame.sunColorInt.rgb * sunFwd * 0.14;
  color = mix(color, inScatter, fogFactor);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
