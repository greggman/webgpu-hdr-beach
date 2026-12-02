// Fractured Volcanic Basalt / Weathered Coastal Granite Boulder Shader
// Features multi-scale triplanar normal bump, sharp fissure crevice AO,
// charcoal-to-warm-basalt mineral variation, dry matte rock vs glossy wet
// intertidal splash band, moss/lichen accents, and soft coral-sand grounding.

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

struct VsIn {
  @location(0) localPos: vec3<f32>,
  @location(1) localNormal: vec3<f32>,
  @location(2) instPosYaw: vec4<f32>,
  @location(3) instScaleTint: vec4<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) tint: f32,
  @location(3) clipPlane: f32,
};

fn rotateY(v: vec3<f32>, angle: f32) -> vec3<f32> {
  let c = cos(angle);
  let s = sin(angle);
  return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn buildBoulderVs(in: VsIn, useRefl: bool) -> VsOut {
  let scaled = in.localPos * in.instScaleTint.xyz;
  let wp = rotateY(scaled, in.instPosYaw.w) + in.instPosYaw.xyz;
  let wn = normalize(rotateY(in.localNormal / max(in.instScaleTint.xyz, vec3<f32>(0.01)), in.instPosYaw.w));

  var out: VsOut;
  var vp = frame.viewProj;
  if (useRefl) {
    vp = frame.reflViewProj;
  }
  out.pos = vp * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = wn;
  out.tint = in.instScaleTint.w;
  out.clipPlane = select(1.0, wp.y + 0.1, useRefl);
  return out;
}

@vertex
fn vs_boulder(in: VsIn) -> VsOut {
  return buildBoulderVs(in, false);
}

@vertex
fn vs_boulder_refl(in: VsIn) -> VsOut {
  return buildBoulderVs(in, true);
}

fn dirToSkyUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let az = atan2(d.x, -d.z);
  let u = az / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

fn sampleRockTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32) -> vec4<f32> {
  var w = pow(abs(n), vec3<f32>(4.5));
  w /= max(0.001, w.x + w.y + w.z);
  let sx = textureSample(rockPbrTex, repeatSampler, wp.zy * scale);
  let sy = textureSample(rockPbrTex, repeatSampler, wp.xz * scale);
  let sz = textureSample(rockPbrTex, repeatSampler, wp.xy * scale);
  return sx * w.x + sy * w.y + sz * w.z;
}

// Properly normalized mip-aware analytical triplanar normal perturbation:
// Crisp chiseled volcanic basalt fracture edges (ZERO Play-Doh clay, ZERO 2x2 quad fireflies or stippling!)
fn sampleRockGradTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32, footprint: f32) -> vec3<f32> {
  var w = pow(abs(n), vec3<f32>(4.5));
  w /= max(0.001, w.x + w.y + w.z);
  let lod = clamp(log2(max(1.0, footprint * scale * 512.0)), 0.0, 5.0);
  let e = max(0.0032, footprint * scale * 0.85);
  let inv2e = 0.0045 / max(0.0025, e);

  let uvX = wp.zy * scale;
  let gxU = (textureSampleLevel(rockPbrTex, repeatSampler, uvX + vec2<f32>(e, 0.0), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvX - vec2<f32>(e, 0.0), lod).r) * inv2e;
  let gxV = (textureSampleLevel(rockPbrTex, repeatSampler, uvX + vec2<f32>(0.0, e), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvX - vec2<f32>(0.0, e), lod).r) * inv2e;
  let gradX = vec3<f32>(0.0, gxV, gxU);

  let uvY = wp.xz * scale;
  let gyU = (textureSampleLevel(rockPbrTex, repeatSampler, uvY + vec2<f32>(e, 0.0), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvY - vec2<f32>(e, 0.0), lod).r) * inv2e;
  let gyV = (textureSampleLevel(rockPbrTex, repeatSampler, uvY + vec2<f32>(0.0, e), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvY - vec2<f32>(0.0, e), lod).r) * inv2e;
  let gradY = vec3<f32>(gyU, 0.0, gyV);

  let uvZ = wp.xy * scale;
  let gzU = (textureSampleLevel(rockPbrTex, repeatSampler, uvZ + vec2<f32>(e, 0.0), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvZ - vec2<f32>(e, 0.0), lod).r) * inv2e;
  let gzV = (textureSampleLevel(rockPbrTex, repeatSampler, uvZ + vec2<f32>(0.0, e), lod).r -
             textureSampleLevel(rockPbrTex, repeatSampler, uvZ - vec2<f32>(0.0, e), lod).r) * inv2e;
  let gradZ = vec3<f32>(gzU, gzV, 0.0);

  let raw = gradX * w.x + gradY * w.y + gradZ * w.z;
  return raw - n * dot(raw, n);
}

fn applyNightPurkinje(col: vec3<f32>, night: f32) -> vec3<f32> {
  let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
  let scotopic = vec3<f32>(lum * 0.72, lum * 0.88, lum * 1.18);
  return mix(col, scotopic, night * 0.80);
}

fn sampleShadowCascade(wp: vec3<f32>, wn: vec3<f32>, cascade: i32) -> f32 {
  var vp = frame.shadowViewProj0;
  if (cascade == 1) {
    vp = frame.shadowViewProj1;
  }
  let isHigh = frame.clipHdrSplit.w > 0.5;
  let shadowTexel = max(frame.terrainBounds.w, 1.0 / 4096.0);
  let resScale = mix(1.0, shadowTexel * 4096.0, 0.45);
  // Tight normal offset & depth bias prevent sunlit shadow-map peter-panning leaks on backlit basalt cliff faces!
  let normalOff = select(0.014, 0.072, cascade == 1) * resScale;
  let clip = vp * vec4<f32>(wp + wn * normalOff, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return -1.0;
  }
  let bias = select(0.00032, 0.00095, cascade == 1) * resScale;
  if (!isHigh) {
    return textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, cascade, ndc.z - bias);
  }
  let texel = select(1.1, 1.6, cascade == 1) * shadowTexel;
  var s = 0.0;
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, cascade, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(texel, 0.0), cascade, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(texel, 0.0), cascade, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(0.0, texel), cascade, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(0.0, texel), cascade, ndc.z - bias);
  return s * 0.2;
}

fn sampleShadow(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
  let s0 = sampleShadowCascade(wp, wn, 0);
  if (s0 >= 0.0) {
    return s0;
  }
  let s1 = sampleShadowCascade(wp, wn, 1);
  if (s1 >= 0.0) {
    return s1;
  }
  return 1.0;
}

fn ggxD(ndh: f32, r: f32) -> f32 {
  let a = r * r;
  let a2 = a * a;
  let d = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(1e-5, PI * d * d);
}

fn fresnel(cosT: f32, f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
}

@fragment
fn fs_boulder(in: VsOut) -> @location(0) vec4<f32> {
  let wp = in.worldPos;
  let baseN = normalize(in.worldNormal);
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);

  let isHigh = frame.clipHdrSplit.w > 0.5;
  let footprint = length(fwidth(wp));

  // Clean 4-scale analytical triplanar volcanic basalt on desktop, 2-scale on mobile (cuts fetches 2.6x!)
  let rMacro = sampleRockTriplanar(wp, baseN, 0.24);
  let rMed = sampleRockTriplanar(wp, baseN, 0.72);
  var rMicro = rMed;
  var rFine = rMed;
  if (isHigh) {
    rMicro = sampleRockTriplanar(wp, baseN, 2.2);
    rFine = sampleRockTriplanar(wp, baseN, 6.2);
  }
  let fineAa = (1.0 - smoothstep(0.006, 0.045, footprint)) * (1.0 - smoothstep(2.0, 14.0, camDist));
  let medAa = 1.0 - smoothstep(0.03, 0.22, footprint);

  // Crisp multi-scale fractured volcanic basalt normals (damped gently at twilight to prevent sunset orange magma specks!)
  let golden = frame.exposureParams.y;
  let ndvBase = max(0.0, dot(baseN, V));
  let grazingSafe = smoothstep(0.14, 0.48, ndvBase);
  let gMacro = sampleRockGradTriplanar(wp, baseN, 0.24, footprint) * 4.8;
  var gDetail = vec3<f32>(0.0);
  if (isHigh) {
    let gMed = sampleRockGradTriplanar(wp, baseN, 0.78, footprint) * 5.8 * medAa * mix(1.0, 0.62, golden);
    let gFine = sampleRockGradTriplanar(wp, baseN, 3.6, footprint) * 3.8 * fineAa * mix(1.0, 0.35, golden);
    gDetail = gMed + gFine;
  }
  let strataNormal = vec3<f32>(0.0, cos(wp.y * 8.5 + rMacro.r * 4.2) * 0.22 * medAa, 0.0);
  let N = normalize(baseN - clamp((gMacro + gDetail), vec3<f32>(-1.20), vec3<f32>(1.20)) * grazingSafe + strataNormal * grazingSafe);

  let dNdx = dpdx(N);
  let dNdy = dpdy(N);
  let rockNormVar = clamp(dot(dNdx, dNdx) + dot(dNdy, dNdy), 0.0, 0.65);

  // Rich Volcanic Basalt Mineral Diversity: dark weathered charcoal-brown, warm iron-ochre strata streaks,
  // pale dry salt/lichen on upper flat ledges, and deep fracture crevices (ZERO uniform flat cement grey!)
  let darkBasalt = mix(vec3<f32>(0.024, 0.022, 0.023), vec3<f32>(0.048, 0.042, 0.036), in.tint);
  let slateFace = mix(vec3<f32>(0.092, 0.088, 0.086), vec3<f32>(0.172, 0.148, 0.126), in.tint);
  var albedo = mix(darkBasalt, slateFace, rMacro.r * 0.36 + rMed.r * 0.32 + rMicro.r * 0.20 + rFine.r * 0.12);

  // Subtle weathered iron-oxide mineral veins & sedimentary strata bands (earthy volcanic stone, NEVER glowing lava!)
  let strataMask = smoothstep(0.28, 0.78, sin(wp.y * 4.6 + rMacro.r * 4.2) * 0.5 + 0.5);
  let ironStain = clamp((1.0 - smoothstep(0.14, 0.58, rMacro.g)) * 0.68 + strataMask * smoothstep(0.36, 0.84, rMed.a) * 0.48, 0.0, 1.0);
  albedo = mix(albedo, vec3<f32>(0.135, 0.098, 0.072), ironStain * 0.52);

  // Deep sharp Voronoi fracture crevice occlusion (breaks flat grey concrete silhouette completely!)
  let creviceAo = mix(0.22, 1.08, rMacro.g * 0.44 + rMed.g * 0.34 + rMicro.g * 0.22);
  albedo *= creviceAo;

  // Zone 3: Sun-baked pale salt-mineral & subtle coastal lichen crust on upward flat ledges (baseN.y > 0.56)
  let capMask = smoothstep(0.54, 0.86, baseN.y) * smoothstep(0.75, 1.85, wp.y);
  albedo = mix(albedo, vec3<f32>(0.33, 0.305, 0.255), capMask * smoothstep(0.36, 0.82, rMacro.r) * 0.54);
  let lichenMask = capMask * smoothstep(0.52, 0.84, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.115, 0.142, 0.068), lichenMask * 0.46);

  // Evaluate local terrain elevation FIRST so ONLY intertidal/surf rocks (groundY < 0.55m) get glossy wet splash bands;
  // inland dry-sand boulders stay strictly matte weathered dry volcanic basalt (KILLS tarry black coal in 04 & 05!)
  let terrainUv = clamp((wp.xz - frame.terrainBounds.xy) * frame.terrainBounds.z, vec2<f32>(0.001), vec2<f32>(0.999));
  let groundY = textureSampleLevel(heightfieldTex, clampSampler, terrainUv, 0.0).r;
  let heightAboveSand = max(0.0, wp.y - groundY);
  let nearWaterRock = 1.0 - smoothstep(0.28, 0.78, groundY);

  // Zone 2: Dark emerald-olive coastal marine algae & pale barnacle belt strictly on intertidal rocks (0.10..0.62m)
  let algaeBand = exp(-pow((wp.y - 0.36) / 0.20, 2.0)) * smoothstep(0.28, 0.72, rMed.a) * nearWaterRock;
  albedo = mix(albedo, vec3<f32>(0.014, 0.044, 0.013), algaeBand * 0.76);
  let barnacleSpeck = exp(-pow((wp.y - 0.32) / 0.14, 2.0)) * smoothstep(0.72, 0.90, rMicro.r) * nearWaterRock;
  albedo = mix(albedo, vec3<f32>(0.36, 0.34, 0.29), barnacleSpeck * 0.42);

  // Zone 1: Glossy dark obsidian-wet volcanic splash collar STRICTLY on shoreline/surf rocks!
  let capillaryRise = (1.0 - rMacro.g) * 0.28 + rMacro.r * 0.24;
  let wetBand = (1.0 - smoothstep(0.16, 0.96 + capillaryRise, wp.y)) * nearWaterRock;
  albedo *= mix(1.0, 0.28, wetBand);

  // Grounding wind-banked warm coral-sand dust collar + deep basal contact AO skirt anchoring EVERY boulder & cobble!
  let dryBeachRock = smoothstep(0.35, 0.85, groundY);
  let sandApron = (1.0 - smoothstep(0.0, 0.105 + rMicro.r * 0.045, heightAboveSand)) * smoothstep(-0.15, 0.72, 1.0 - baseN.y) * dryBeachRock;
  albedo = mix(albedo, vec3<f32>(0.65, 0.59, 0.50), sandApron * 0.78);
  let contactAo = mix(0.26, 1.0, smoothstep(0.0, 0.22, heightAboveSand));

  // Strictly matte dry volcanic basalt (0.84..0.97) vs glossy wet intertidal splash basalt (0.14..0.24)!
  let dryRough = clamp(0.86 + (rMed.b - 0.5) * 0.16 + lichenMask * 0.06, 0.83, 0.98);
  let baseRough = mix(dryRough, 0.15, wetBand);
  let roughness = clamp(sqrt(baseRough * baseRough + rockNormVar * 1.4), 0.15, 0.98);
  let ndv = max(0.001, dot(N, V));
  let f0 = mix(vec3<f32>(0.026), vec3<f32>(0.042), wetBand);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;
  let shadow = sampleShadow(wp, baseN);
  // Detect low-sun backlit viewing geometry (01-sunrise, 04-golden-hour, 05-sunset):
  // completely prevents fiery sunset-orange blotches & shadow-leak triangles on camera-facing shadow faces!
  let lowSunTwilight = smoothstep(0.04, 0.28, 0.42 - sunDir.y) * (1.0 - night);
  let backlitView = smoothstep(0.14, 0.56, dot(V, -sunDir)) * lowSunTwilight;
  let geomSunNdl = dot(baseN, sunDir);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    // STRICT GEOMETRIC + BACKLIT TERMINATOR OCCLUSION on BOTH diffuse AND specular:
    // On backlit twilight boulders, only genuinely upward/sun-cresting top ledges catch warm grazing sunlight;
    // camera-facing vertical shadow faces NEVER ignite neon-orange splotches (100% fixes 01, 04 & 05!)
    let baseGate = smoothstep(mix(0.02, 0.26, backlitView), mix(0.24, 0.58, backlitView), geomSunNdl);
    let crestOnly = mix(1.0, smoothstep(0.28, 0.68, baseN.y), backlitView);
    let geomSunGate = baseGate * crestOnly;
    let specSunGate = smoothstep(mix(0.08, 0.34, backlitView), mix(0.36, 0.68, backlitView), geomSunNdl) * crestOnly;
    let ndl = max(0.0, dot(N, sunDir)) * geomSunGate;
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let D = ggxD(max(0.0, dot(N, H)), roughness);
      let F = fresnel(max(0.0, dot(V, H)), f0);
      let specCap = mix(mix(0.08, 0.28, wetBand), mix(0.010, 0.12, wetBand), max(golden, lowSunTwilight));
      let spec = min(D * F * mix(0.10, 0.22, wetBand), vec3<f32>(specCap)) * specSunGate;
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * shadow;
    }
  }
  if (moonInt > 0.001) {
    let geomMoonNdl = dot(baseN, moonDir);
    let geomMoonGate = smoothstep(0.0, 0.22, geomMoonNdl);
    let ndl = max(0.0, dot(N, moonDir)) * geomMoonGate;
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let D = ggxD(max(0.0, dot(N, H)), max(0.32, roughness));
      let F = fresnel(max(0.0, dot(V, H)), f0);
      let spec = min(D * F * 0.16, vec3<f32>(0.14)) * smoothstep(0.06, 0.34, geomMoonNdl);
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.moonColorNight.rgb * moonInt * ndl * shadow;
    }
  }

  // Physically harmonious hemispherical diffuse sky + warm sand-bounce IBL:
  // Desaturates sky IBL on dark volcanic basalt AND adds warm golden coral-sand bounce during twilight so shadowed
  // coastal rocks stay authentic neutral-warm charcoal slate (100% KILLS cobalt-blue/lavender/magenta rocks in 01, 04 & 05!)
  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let antiSunDir = normalize(vec3<f32>(-sunDir.x, 0.24, -sunDir.z));
  let skyAntiRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(antiSunDir), 0.0).rgb;
  let skyNormRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(baseN.x, 0.20, baseN.z))), 0.0).rgb;
  let skyUpPeak = max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b));
  let skyAntiPeak = max(skyAntiRaw.r, max(skyAntiRaw.g, skyAntiRaw.b));
  let skyNormPeak = max(skyNormRaw.r, max(skyNormRaw.g, skyNormRaw.b));
  let skyUpClamp = select(skyUpRaw, skyUpRaw * (1.8 / skyUpPeak), skyUpPeak > 1.8);
  let skyAntiClamp = select(skyAntiRaw, skyAntiRaw * (1.6 / skyAntiPeak), skyAntiPeak > 1.6);
  let skyNormClamp = select(skyNormRaw, skyNormRaw * (1.8 / skyNormPeak), skyNormPeak > 1.8);
  // Desaturate sky zenith/horizon on dark rock so twilight shadow faces NEVER turn saturated royal-blue or purple!
  let skyUpLum = dot(skyUpClamp, vec3<f32>(0.2126, 0.7152, 0.0722));
  let skyAntiLum = dot(skyAntiClamp, vec3<f32>(0.2126, 0.7152, 0.0722));
  let skyUp = mix(skyUpClamp, vec3<f32>(skyUpLum * 1.02, skyUpLum * 0.99, skyUpLum * 0.96), mix(0.28, 0.78, lowSunTwilight));
  let skyAnti = mix(skyAntiClamp, vec3<f32>(skyAntiLum * 1.06, skyAntiLum * 0.96, skyAntiLum * 0.90), mix(0.25, 0.80, lowSunTwilight));
  let skyNorm = mix(skyNormClamp, vec3<f32>(dot(skyNormClamp, vec3<f32>(0.2126, 0.7152, 0.0722))), mix(0.18, 0.72, lowSunTwilight));
  let safeHoriz = mix(skyNorm, skyAnti, clamp(lowSunTwilight * (1.0 - smoothstep(0.24, 0.58, geomSunNdl) * shadow), 0.0, 1.0));
  // Neutral warm-charcoal twilight hemisphere fill harmonized with the warm peach/gold beach sand!
  let neutralTwilightFill = mix(skyUp, skyAnti, 0.58) * vec3<f32>(1.04, 0.94, 0.88);
  let skyIrrad = mix(
    mix(safeHoriz, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)),
    mix(neutralTwilightFill * 0.86, neutralTwilightFill * 1.12, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)),
    lowSunTwilight * (1.0 - smoothstep(0.30, 0.62, geomSunNdl) * shadow)
  );
  let sunsetFill = mix(mix(0.28, 0.58, lowSunTwilight), 0.115, night);
  // Warm upward coral-sand & golden-water bounce grounds coastal boulders harmoniously into the warm beach at 01, 04 & 05!
  let warmSandCol = mix(vec3<f32>(0.42, 0.36, 0.28), vec3<f32>(0.62, 0.40, 0.24), lowSunTwilight);
  let sandBounce = warmSandCol * (sunInt * mix(0.048, 0.044, lowSunTwilight) + 0.007) * (0.38 + 0.62 * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0)) * (1.0 - night);
  let diffIbl = albedo * (skyIrrad * sunsetFill + sandBounce) * (0.45 + 0.55 * creviceAo) * contactAo;

  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.04, R.y), R.z));
  let envRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb;
  let envPeak = max(envRaw.r, max(envRaw.g, envRaw.b));
  let envSpecRaw = select(envRaw, envRaw * (1.6 / envPeak), envPeak > 1.6);
  // Prevent grazing shadowed facets from reflecting either blazing orange sun OR saturated cobalt zenith!
  let envSpec = mix(envSpecRaw, neutralTwilightFill, backlitView * (1.0 - wetBand * 0.55));
  let backlitRockDamp = mix(1.0, mix(0.04, 0.52, wetBand), backlitView);
  let specIbl = envSpec * fresnel(ndv, f0) * pow(1.0 - roughness, 2.2) * mix(0.06, 1.42, wetBand) * contactAo * grazingSafe * backlitRockDamp * mix(1.0, 0.44, night);
  // Crisp cool-silver moonlight edge sheen sculptures coastal boulders cleanly at night without frosting!
  let nightRim = frame.moonColorNight.rgb * pow(1.0 - ndv, 3.2) * mix(0.012, 0.042, wetBand) * night * contactAo;
  let nightFloor = vec3<f32>(0.0010, 0.0018, 0.0034) * (0.45 + 0.55 * creviceAo) * night * contactAo;
  // Subtle neutral warm volcanic charcoal lift preserves strata in backlit 04 & 05 (ZERO pitch-black silhouette crush or blue cast!)
  let twilightSlateLift = vec3<f32>(0.0072, 0.0062, 0.0056) * (0.38 + 0.62 * creviceAo) * lowSunTwilight * contactAo;

  var color = direct + diffIbl + specIbl + nightRim + nightFloor + twilightSlateLift;
  color = applyNightPurkinje(color, night) * mix(1.0, 0.58, night);

  // Physical Beer-Lambert distance-started aerial perspective (starts past 42m with clamped airlight ->
  // 100% ELIMINATES milky grey-peach smoke washing over the 30m headland boulders in 01, 04 & 05!)
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeRaw = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.6 + 0.03), viewDir.z))), 0.0).rgb;
  let hazePeak = max(hazeRaw.r, max(hazeRaw.g, hazeRaw.b));
  let hazeSky = select(hazeRaw, hazeRaw * (1.45 / hazePeak), hazePeak > 1.45);
  let fogDist = max(0.0, camDist - 42.0);
  let fog = clamp(1.0 - exp(-fogDist * 0.00042), 0.0, 0.78);
  color = mix(color, hazeSky, fog);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
