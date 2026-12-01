// Coconut Palm Trunks, Coconuts & Backlit SSS Arched Fronds Shader (Round 1 Overhaul)
// - Smooth weathered driftwood-tan fibrous bark (zero sawtooth banding)
// - Rich natural emerald-olive palm fronds + dried golden-brown lower fronds
// - View-sun-aligned warm golden backlit SSS
// - Physically-inspired Purkinje scotopic night desaturation under moonlight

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
@group(0) @binding(4) var palmBarkTex: texture_2d<f32>;
@group(0) @binding(5) var palmFrondAlbedoTex: texture_2d<f32>;
@group(0) @binding(6) var palmFrondNormalTex: texture_2d<f32>;
@group(0) @binding(7) var skyViewLut: texture_2d<f32>;
@group(0) @binding(8) var skyReflLut: texture_2d<f32>;
@group(0) @binding(9) var shadowMapArray: texture_depth_2d_array;

struct PalmVsIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) params: vec4<f32>,
};

struct PalmVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) params: vec4<f32>,
  @location(4) clipPlane: f32,
};

fn applyPalmWind(pos: vec3<f32>, windWeight: f32, phase: f32, isFrond: bool) -> vec3<f32> {
  let t = frame.cameraPosTime.w;
  let windDir = frame.windParams.xy;
  let slowSway = sin(t * 0.85 + phase) * 0.24 + sin(t * 1.45 + phase * 1.7) * 0.08;
  var offset = vec3<f32>(windDir.x * slowSway, 0.0, windDir.y * slowSway) * windWeight;
  if (isFrond) {
    let tipFlutter = sin(t * 2.8 + phase * 2.1 + pos.x * 0.5) * 0.11 * max(0.0, windWeight - 0.6);
    offset += vec3<f32>(windDir.x * tipFlutter, tipFlutter * 0.65, windDir.y * tipFlutter);
  }
  return pos + offset;
}

fn buildPalmVs(in: PalmVsIn, isFrond: bool, useRefl: bool) -> PalmVsOut {
  let wp = applyPalmWind(in.pos, in.params.x, in.params.y, isFrond);
  var vp = frame.viewProj;
  if (useRefl) {
    vp = frame.reflViewProj;
  }
  var out: PalmVsOut;
  out.pos = vp * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = normalize(in.normal);
  out.uv = in.uv;
  out.params = in.params;
  out.clipPlane = select(1.0, wp.y + 0.05, useRefl);
  return out;
}

@vertex
fn vs_palm_wood(in: PalmVsIn) -> PalmVsOut {
  return buildPalmVs(in, false, false);
}

@vertex
fn vs_palm_wood_refl(in: PalmVsIn) -> PalmVsOut {
  return buildPalmVs(in, false, true);
}

@vertex
fn vs_palm_frond(in: PalmVsIn) -> PalmVsOut {
  return buildPalmVs(in, true, false);
}

@vertex
fn vs_palm_frond_refl(in: PalmVsIn) -> PalmVsOut {
  return buildPalmVs(in, true, true);
}

fn dirToSkyUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let az = atan2(d.x, -d.z);
  let u = az / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

fn clampPeak(c: vec3<f32>, maxVal: f32) -> vec3<f32> {
  let peak = max(c.r, max(c.g, c.b));
  return select(c, c * (maxVal / peak), peak > maxVal);
}

fn applyNightPurkinje(col: vec3<f32>, night: f32) -> vec3<f32> {
  let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
  let scotopic = vec3<f32>(lum * 0.72, lum * 0.88, lum * 1.18);
  return mix(col, scotopic, night * 0.78);
}

fn sampleShadow(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
  let clip = frame.shadowViewProj0 * vec4<f32>(wp + wn * 0.04, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  let texel = 1.3 / 4096.0;
  let bias = 0.00055;
  var s = 0.0;
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(texel, texel), 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(texel, texel), 0, ndc.z - bias);
  return s / 3.0;
}

@fragment
fn fs_palm_wood(in: PalmVsOut) -> @location(0) vec4<f32> {
  let barkSample = textureSample(palmBarkTex, repeatSampler, in.uv);

  let wp = in.worldPos;
  let baseN = normalize(in.worldNormal);
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);

  let matType = in.params.z;
  let cVar = in.params.w;

  // Sun-bleached weathered coconut bark with deeply sculpted horizontal annular leaf-scar rings!
  let barkDark = vec3<f32>(0.105, 0.092, 0.078);
  let barkLight = mix(vec3<f32>(0.29, 0.26, 0.225), vec3<f32>(0.37, 0.335, 0.29), cVar);
  var albedo = mix(barkDark, barkLight, barkSample.b * 0.68 + barkSample.a * 0.32);
  var roughness = 0.88 - barkSample.b * 0.10;
  var rootAo = 1.0;

  if (matType > 1.5) {
    // Realistic green-to-warm-brown hanging coconut clusters
    let youngGreen = vec3<f32>(0.085, 0.175, 0.025);
    let ripeBrown = vec3<f32>(0.19, 0.10, 0.028);
    albedo = mix(youngGreen, ripeBrown, cVar) * (0.82 + 0.18 * barkSample.a);
    roughness = 0.32;
  } else if (matType > 0.75) {
    // Chunky fibrous dark brown crownshaft heart beneath fronds
    albedo = vec3<f32>(0.078, 0.048, 0.022) * (0.68 + 0.40 * barkSample.b);
    roughness = 0.94;
  } else {
    // Smooth organic sandy root-bole transition (ZERO artificial sharp painted dark ring at trunk base!)
    let baseFactor = clamp(matType / 0.5, 0.0, 1.0);
    let sandDust = (1.0 - smoothstep(0.0, 0.45, baseFactor)) * 0.55;
    albedo = mix(albedo, vec3<f32>(0.38, 0.34, 0.28), sandDust);
    rootAo = mix(0.68, 1.0, smoothstep(0.0, 0.65, baseFactor));
  }

  let bumpX = (barkSample.r * 2.0 - 1.0) * 0.32;
  let bumpY = (barkSample.g * 2.0 - 1.0) * 0.36;
  let N = normalize(baseN + vec3<f32>(bumpX, bumpY * 0.48, bumpY));

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;
  let shadow = sampleShadow(wp, baseN);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    let H = normalize(V + sunDir);
    let spec = pow(max(0.0, dot(N, H)), mix(14.0, 44.0, 1.0 - roughness)) * (1.0 - roughness) * 0.16;
    direct += (albedo / PI + vec3<f32>(spec)) * frame.sunColorInt.rgb * sunInt * ndl * shadow;
  }
  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    direct += (albedo / PI) * frame.moonColorNight.rgb * moonInt * ndl * shadow * 0.65;
  }

  // Deep cool shadow ambient so backlit sunrise/sunset palm trunks frame as dramatic dark silhouettes!
  let skyUp = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb, 2.2);
  let skyH = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb, 2.2);
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let goldenSil = mix(1.0, 0.42, frame.exposureParams.y);
  let sandBounce = vec3<f32>(0.24, 0.21, 0.16) * (sunInt * 0.024 + 0.004) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0) * goldenSil;
  let ao = (0.56 + 0.44 * barkSample.b) * rootAo;
  var color = direct + albedo * (skyIrrad * 0.18 * goldenSil + sandBounce) * ao;
  color = applyNightPurkinje(color, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00068), 0.0, 0.85);
  color = mix(color, hazeSky, fog);

  if (in.clipPlane < 0.0) {
    discard;
  }
  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_palm_frond(
  in: PalmVsOut,
  @builtin(front_facing) isFront: bool
) -> @location(0) vec4<f32> {
  let albedoAlpha = textureSample(palmFrondAlbedoTex, clampSampler, in.uv);
  let normSss = textureSample(palmFrondNormalTex, clampSampler, in.uv);

  let wp = in.worldPos;
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);

  let baseN = normalize(select(-in.worldNormal, in.worldNormal, isFront));
  let tn = (normSss.xy * 2.0 - 1.0) * 0.36;
  let N = normalize(baseN + vec3<f32>(tn.x, tn.y * 0.35, tn.y));

  // Natural tropical coconut-palm emerald-olive + distinct sun-dried golden-ochre lower fronds & bright young heart spears!
  let isDry = smoothstep(0.84, 0.90, in.params.w);
  let isSpear = smoothstep(0.70, 0.78, in.params.w) * (1.0 - isDry);
  let baseGreen = mix(vec3<f32>(0.54, 0.78, 0.44), vec3<f32>(0.86, 0.92, 0.48), clamp(in.params.w / 0.70, 0.0, 1.0));
  let spearCol = vec3<f32>(1.15, 1.38, 0.42);
  let greenTint = mix(baseGreen, spearCol, isSpear * 0.65);
  let dryCol = vec3<f32>(0.34, 0.23, 0.085) * (0.72 + 0.52 * albedoAlpha.g * 3.0);
  let albedo = mix(albedoAlpha.rgb * greenTint, dryCol, isDry);
  let sssThickness = normSss.b * (1.0 - isDry * 0.65);
  let roughness = mix(normSss.a, 0.82, isDry);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;
  let golden = frame.exposureParams.y;
  let shadow = sampleShadow(wp, baseN);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let rawNdl = dot(N, sunDir);
    let wrapNdl = clamp((rawNdl + 0.18) / 1.18, 0.0, 1.0);
    let H = normalize(V + sunDir);
    let spec = pow(max(0.0, dot(N, H)), 56.0) * (1.0 - roughness) * 0.09 * max(0.0, rawNdl);

    // Warm golden-amber backlit olive translucency at sunrise/sunset & vibrant chartreuse backlit glow at midday!
    let backAlign = pow(clamp(dot(V, -normalize(sunDir + N * 0.22)), 0.0, 1.0), 3.0);
    let sssWarmTint = mix(vec3<f32>(1.45, 1.78, 0.32), vec3<f32>(2.75, 1.05, 0.16), golden);
    let sssCol = albedo * sssWarmTint;
    let sss = sssCol * (backAlign * 1.48 + max(0.0, -rawNdl) * 0.20) * sssThickness;

    let effShadow = mix(0.10, 1.0, shadow);
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec)) * frame.sunColorInt.rgb * sunInt * effShadow;
    direct += sss * frame.sunColorInt.rgb * sunInt * shadow;
  }

  if (moonInt > 0.001) {
    let wrapNdl = clamp((dot(N, moonDir) + 0.22) / 1.22, 0.0, 1.0);
    direct += (albedo / PI) * frame.moonColorNight.rgb * moonInt * wrapNdl * 0.65;
  }

  let skyUp = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb, 2.2);
  let skyH = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb, 2.2);
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let goldenSil = mix(1.0, 0.50, frame.exposureParams.y);
  let sandBounce = vec3<f32>(0.24, 0.20, 0.15) * (sunInt * 0.03 + 0.004) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0) * goldenSil;
  let crownAo = mix(0.32, 1.0, smoothstep(0.0, 0.40, in.params.z));
  var color = direct + albedo * (skyIrrad * 0.19 * goldenSil + sandBounce) * crownAo;

  let ndv = max(0.001, dot(N, V));
  let fres = 0.012 + 0.065 * pow(1.0 - ndv, 4.5);
  color += clampPeak(skyUp, 1.4) * fres * (1.0 - roughness) * 0.14 * crownAo;

  // Apply realistic Purkinje scotopic desaturation at night (kills glowing neon green crowns!)
  color = applyNightPurkinje(color, night) * mix(1.0, 0.58, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00068), 0.0, 0.85);
  color = mix(color, hazeSky, fog);

  // Smooth anti-aliased leaflet silhouette reduces comb-like moire against bright sky!
  let sharpAlpha = clamp((albedoAlpha.a - 0.40) / max(0.08, fwidth(albedoAlpha.a) * 1.15) + 0.5, 0.0, 1.0);
  if (in.clipPlane < 0.0 || albedoAlpha.a < 0.30) {
    discard;
  }
  return vec4<f32>(max(color, vec3<f32>(0.0)), sharpAlpha);
}
