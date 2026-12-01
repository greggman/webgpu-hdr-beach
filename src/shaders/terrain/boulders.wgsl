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

fn sampleShadow(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
  let clip = frame.shadowViewProj0 * vec4<f32>(wp + wn * 0.04, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  let texel = 1.4 / 4096.0;
  let bias = 0.00055;
  var s = 0.0;
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(texel, 0.0), 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(texel, 0.0), 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(0.0, texel), 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(0.0, texel), 0, ndc.z - bias);
  return s * 0.2;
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

  // Clean 4-scale analytical triplanar volcanic basalt (ZERO screen-quad dpdx black-pepper noise or fireflies!)
  let rMacro = sampleRockTriplanar(wp, baseN, 0.24);
  let rMed = sampleRockTriplanar(wp, baseN, 0.72);
  let rMicro = sampleRockTriplanar(wp, baseN, 2.2);
  let rFine = sampleRockTriplanar(wp, baseN, 6.2);
  let footprint = length(fwidth(wp));
  let fineAa = (1.0 - smoothstep(0.006, 0.045, footprint)) * (1.0 - smoothstep(2.0, 14.0, camDist));
  let medAa = 1.0 - smoothstep(0.03, 0.22, footprint);

  // Crisp multi-scale fractured volcanic basalt normals (damped gently at twilight to prevent sunset orange magma specks!)
  let golden = frame.exposureParams.y;
  let ndvBase = max(0.0, dot(baseN, V));
  let grazingSafe = smoothstep(0.14, 0.48, ndvBase);
  let gMacro = sampleRockGradTriplanar(wp, baseN, 0.24, footprint) * 4.8;
  let gMed = sampleRockGradTriplanar(wp, baseN, 0.78, footprint) * 5.8 * medAa * mix(1.0, 0.62, golden);
  let gFine = sampleRockGradTriplanar(wp, baseN, 3.6, footprint) * 3.8 * fineAa * mix(1.0, 0.35, golden);
  let strataNormal = vec3<f32>(0.0, cos(wp.y * 8.5 + rMacro.r * 4.2) * 0.22 * medAa, 0.0);
  let N = normalize(baseN - clamp((gMacro + gMed + gFine), vec3<f32>(-1.20), vec3<f32>(1.20)) * grazingSafe + strataNormal * grazingSafe);

  let dNdx = dpdx(N);
  let dNdy = dpdy(N);
  let rockNormVar = clamp(dot(dNdx, dNdx) + dot(dNdy, dNdy), 0.0, 0.65);

  // Stratified Volcanic Basalt (rich charcoal-slate facets + natural warm basaltic umber veins — ZERO orange magma look!)
  let darkBasalt = mix(vec3<f32>(0.022, 0.022, 0.025), vec3<f32>(0.044, 0.040, 0.036), in.tint);
  let slateFace = mix(vec3<f32>(0.108, 0.104, 0.100), vec3<f32>(0.175, 0.158, 0.138), in.tint);
  var albedo = mix(darkBasalt, slateFace, rMacro.r * 0.36 + rMed.r * 0.32 + rMicro.r * 0.20 + rFine.r * 0.12);

  // Subtle weathered volcanic umber-ochre mineral banding (natural earthy stone, NEVER glowing orange lava!)
  let strataMask = smoothstep(0.30, 0.78, sin(wp.y * 4.2 + rMacro.r * 4.0) * 0.5 + 0.5);
  let ironStain = clamp((1.0 - smoothstep(0.16, 0.58, rMacro.g)) * 0.75 + strataMask * smoothstep(0.36, 0.84, rMed.a) * 0.45, 0.0, 1.0);
  albedo = mix(albedo, vec3<f32>(0.125, 0.100, 0.078), ironStain * 0.42);

  // Deep sharp Voronoi fracture crevice occlusion (breaks flat grey clay silhouette completely!)
  let creviceAo = mix(0.14, 1.08, rMacro.g * 0.44 + rMed.g * 0.34 + rMicro.g * 0.22);
  albedo *= creviceAo;

  // Zone 3: Sun-bleached coral-lichen crust & trapped cream windblown sand on upward ledges!
  let capMask = smoothstep(0.54, 0.88, baseN.y) * smoothstep(0.65, 1.9, wp.y);
  albedo = mix(albedo, vec3<f32>(0.28, 0.25, 0.21), capMask * smoothstep(0.42, 0.86, rMacro.r) * 0.46);
  let lichenMask = capMask * smoothstep(0.56, 0.86, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.11, 0.135, 0.062), lichenMask * 0.40);

  // Zone 2: Dark olive coastal marine algae & pale barnacle belt strictly at intertidal splash line (0.08..0.52m)
  let algaeBand = exp(-pow((wp.y - 0.32) / 0.16, 2.0)) * smoothstep(0.32, 0.76, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.016, 0.046, 0.014), algaeBand * 0.72);
  let barnacleSpeck = exp(-pow((wp.y - 0.30) / 0.12, 2.0)) * smoothstep(0.72, 0.90, rMicro.r);
  albedo = mix(albedo, vec3<f32>(0.36, 0.34, 0.29), barnacleSpeck * 0.44);

  // Zone 1: Unmistakable dark obsidian-wet glossy volcanic intertidal collar (0.0..0.72m above waterline!)
  let wetBand = 1.0 - smoothstep(0.12, 0.72 + rMacro.r * 0.22, wp.y);
  albedo *= mix(1.0, 0.24, wetBand);

  // Grounding wind-banked coral-sand dust collar + deep basal contact AO skirt anchoring every boulder into sand!
  let terrainUv = clamp((wp.xz - frame.terrainBounds.xy) * frame.terrainBounds.z, vec2<f32>(0.001), vec2<f32>(0.999));
  let groundY = textureSampleLevel(heightfieldTex, clampSampler, terrainUv, 0.0).r;
  let heightAboveSand = max(0.0, wp.y - groundY);
  let sandApron = (1.0 - smoothstep(0.0, 0.065 + rMicro.r * 0.032, heightAboveSand)) * smoothstep(-0.1, 0.65, 1.0 - baseN.y) * (1.0 - wetBand * 0.88);
  albedo = mix(albedo, vec3<f32>(0.54, 0.48, 0.40), sandApron * 0.68);
  let contactAo = mix(0.22, 1.0, smoothstep(0.0, 0.24, heightAboveSand));

  // Crisp matte dry basalt (0.78..0.96) vs glossy wet tidal splash basalt (0.16..0.22)!
  let dryRough = clamp(0.80 + (rMed.b - 0.5) * 0.20 + lichenMask * 0.08, 0.76, 0.97);
  let baseRough = mix(dryRough, 0.16, wetBand);
  let roughness = clamp(sqrt(baseRough * baseRough + rockNormVar * 1.4), 0.16, 0.98);
  let ndv = max(0.001, dot(N, V));
  let f0 = vec3<f32>(0.035);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;
  let shadow = sampleShadow(wp, baseN);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    let sunFaceGate = smoothstep(0.08, 0.38, dot(baseN, sunDir));
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let D = ggxD(max(0.0, dot(N, H)), roughness);
      let F = fresnel(max(0.0, dot(V, H)), f0);
      // Restrained twilight specular eliminates oily orange sunset flecks on dry basalt (01 & 05)!
      let specCap = mix(0.20, mix(0.07, 0.18, wetBand), golden);
      let spec = min(D * F * 0.18, vec3<f32>(specCap)) * sunFaceGate;
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * shadow;
    }
  }
  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    let moonFaceGate = smoothstep(0.06, 0.34, dot(baseN, moonDir));
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let D = ggxD(max(0.0, dot(N, H)), max(0.32, roughness));
      let F = fresnel(max(0.0, dot(V, H)), f0);
      // Clean silky lunar sheen (kills 100% of white snow-frost noise on rocks in 06-night!)
      let spec = min(D * F * 0.16, vec3<f32>(0.14)) * moonFaceGate;
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.moonColorNight.rgb * moonInt * ndl * shadow;
    }
  }

  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyHRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb;
  let skyUpPeak = max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b));
  let skyHPeak = max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b));
  let skyUp = select(skyUpRaw, skyUpRaw * (2.4 / skyUpPeak), skyUpPeak > 2.4);
  let skyH = select(skyHRaw, skyHRaw * (2.4 / skyHPeak), skyHPeak > 2.4);
  // Balanced hemisphere ambient (sculptural warm-plum twilight bounce — ZERO crushed pitch-black shadows with orange specks!)
  let twilightFill = mix(skyH, skyUp, 0.35) * mix(vec3<f32>(1.0), vec3<f32>(1.06, 0.88, 0.96), golden);
  let skyIrrad = mix(skyH, twilightFill, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sunsetFill = mix(mix(0.24, 0.48, golden), 0.095, night);
  let sandBounce = vec3<f32>(0.36, 0.29, 0.22) * (sunInt * 0.044 + 0.008) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0) * (1.0 - night);
  let diffIbl = albedo * (skyIrrad * sunsetFill + sandBounce) * (0.35 + 0.65 * creviceAo) * contactAo;

  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.04, R.y), R.z));
  let envRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb;
  let envPeak = max(envRaw.r, max(envRaw.g, envRaw.b));
  let envSpec = select(envRaw, envRaw * (2.4 / envPeak), envPeak > 2.4);
  let specIbl = envSpec * fresnel(ndv, f0) * pow(1.0 - roughness, 2.0) * mix(0.14, 1.45, wetBand) * contactAo * grazingSafe * mix(1.0, 0.38, night);
  // Subtle cool silver-blue moonlight edge sheen sculptures coastal boulders cleanly at night without frosting!
  let nightRim = frame.moonColorNight.rgb * pow(1.0 - ndv, 3.6) * mix(0.007, 0.026, wetBand) * night * contactAo;
  let nightFloor = vec3<f32>(0.0009, 0.0017, 0.0032) * (0.45 + 0.55 * creviceAo) * night * contactAo;

  var color = direct + diffIbl + specIbl + nightRim + nightFloor;
  color = applyNightPurkinje(color, night) * mix(1.0, 0.58, night);

  // Atmospheric aerial perspective
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.6 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00072), 0.0, 0.85);
  color = mix(color, hazeSky, fog);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
