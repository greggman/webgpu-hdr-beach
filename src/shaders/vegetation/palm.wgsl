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

  // Rugged sun-bleached silver-tan to weathered brown ringed coconut bark (clearly legible in 08-overview, NEVER crushed charcoal!)
  let barkDark = mix(vec3<f32>(0.175, 0.152, 0.128), vec3<f32>(0.225, 0.195, 0.165), cVar);
  let barkLight = mix(vec3<f32>(0.42, 0.375, 0.32), vec3<f32>(0.54, 0.485, 0.42), cVar);
  var albedo = mix(barkDark, barkLight, barkSample.b * 0.58 + barkSample.a * 0.42);
  var roughness = 0.92 - barkSample.b * 0.10;
  var rootAo = 1.0;

  if (matType > 1.5) {
    // Prominent glossy tropical lime-green & warm golden-amber coconut clusters clearly visible under crowns!
    let youngGreen = vec3<f32>(0.12, 0.26, 0.032);
    let goldenRipe = vec3<f32>(0.32, 0.19, 0.042);
    albedo = mix(youngGreen, goldenRipe, cVar) * (0.85 + 0.15 * barkSample.a);
    roughness = 0.26;
  } else if (matType > 0.75) {
    // Chunky fibrous dark brown crownshaft heart beneath fronds
    albedo = vec3<f32>(0.078, 0.048, 0.022) * (0.68 + 0.40 * barkSample.b);
    roughness = 0.94;
  } else {
    // Organic weathered mossy/earthy root-bole transition grounding trunk cleanly into sand/humus!
    let baseFactor = clamp(matType / 0.5, 0.0, 1.0);
    let mossBase = (1.0 - smoothstep(0.0, 0.55, baseFactor)) * smoothstep(0.32, 0.76, barkSample.a);
    albedo = mix(albedo, vec3<f32>(0.16, 0.18, 0.11), mossBase * 0.45);
    rootAo = mix(0.58, 1.0, smoothstep(0.0, 0.65, baseFactor));
  }

  let bumpX = (barkSample.r * 2.0 - 1.0) * 0.48;
  let bumpY = (barkSample.g * 2.0 - 1.0) * 0.62;
  let N = normalize(baseN + vec3<f32>(bumpX, bumpY * 0.55, bumpY));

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

  // Balanced sky + warm sunlit coral-sand bounce lifts shaded palm trunks in 08-overview to natural fibrous silver-tan
  // while keeping backlit sunrise/sunset trunks cleanly sculpted silhouettes (ZERO pale fogged sticks in 01-sunrise!)
  let skyUp = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb, 2.2);
  let skyH = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb, 2.2);
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let goldenSil = mix(1.0, 0.26, frame.exposureParams.y);
  let sandBounce = vec3<f32>(0.44, 0.39, 0.31) * (sunInt * 0.072 + 0.006) * (0.45 + 0.55 * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0)) * goldenSil * (1.0 - night);
  let ao = (0.62 + 0.38 * barkSample.b) * rootAo;
  var color = direct + albedo * (skyIrrad * 0.34 * goldenSil + sandBounce) * ao;
  color = applyNightPurkinje(color, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeRaw = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let hazeSky = clampPeak(hazeRaw, 1.45);
  let fog = clamp(1.0 - exp(-max(0.0, camDist - 42.0) * 0.00044), 0.0, 0.80);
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

  // Wide organic botanical crown variety across trees (deep dark pine-emerald elders, lush mid-emerald,
  // sunlit warm golden-olive palms, bright chartreuse spears, & weathered golden-brown dead fronds!)
  let isDry = smoothstep(0.84, 0.90, in.params.w);
  let isSpear = smoothstep(0.70, 0.78, in.params.w) * (1.0 - isDry);
  let treeHue = clamp(in.params.w / 0.68, 0.0, 1.0);
  let deepElder = vec3<f32>(0.14, 0.44, 0.20);
  let midEmerald = vec3<f32>(0.42, 0.68, 0.20);
  let warmSunOlive = vec3<f32>(0.84, 0.88, 0.24);
  let baseGreen = select(
    mix(deepElder, midEmerald, treeHue * 2.0),
    mix(midEmerald, warmSunOlive, (treeHue - 0.5) * 2.0),
    treeHue > 0.5
  );
  let spearCol = vec3<f32>(0.90, 1.12, 0.28);
  let greenTint = mix(baseGreen, spearCol, isSpear * 0.70);
  let dryCol = vec3<f32>(0.34, 0.24, 0.115) * (0.72 + 0.48 * albedoAlpha.g * 3.0);
  let albedo = mix(albedoAlpha.rgb * greenTint, dryCol, isDry);
  let sssThickness = normSss.b * (1.0 - isDry * 0.72);
  let roughness = mix(clamp(normSss.a * 0.80, 0.24, 0.42), 0.86, isDry);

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
    let wrapNdl = clamp((rawNdl + mix(0.16, 0.04, golden)) / mix(1.16, 1.04, golden), 0.0, 1.0);
    let H = normalize(V + sunDir);
    let spec = pow(max(0.0, dot(N, H)), 64.0) * (1.0 - roughness) * 0.14 * max(0.0, rawNdl);

    // Strictly edge-weighted warm backlit SSS: backlit sunrise/sunset headland palms read as dark warm
    // silhouettes with blazing golden-amber frond rims (ZERO washed-out lime-green distant silhouettes!)
    let backAlign = pow(clamp(dot(V, -normalize(sunDir + N * 0.20)), 0.0, 1.0), mix(3.2, 4.6, golden));
    let edgeThin = smoothstep(0.18, 0.92, in.uv.x) * (0.45 + 0.55 * abs(in.uv.y - 0.5) * 2.0);
    let sssWarmTint = mix(vec3<f32>(1.35, 1.68, 0.26), vec3<f32>(2.90, 0.95, 0.14), golden);
    let sssCol = albedo * sssWarmTint;
    let sss = sssCol * (backAlign * 1.42 * mix(0.65 + 0.35 * edgeThin, edgeThin, golden) + max(0.0, -rawNdl) * mix(0.16, 0.05, golden)) * sssThickness;

    let effShadow = mix(0.08, 1.0, shadow);
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec)) * frame.sunColorInt.rgb * sunInt * effShadow;
    direct += sss * frame.sunColorInt.rgb * sunInt * shadow;
  }

  if (moonInt > 0.001) {
    let rawM = dot(N, moonDir);
    let wrapNdl = clamp((rawM + 0.26) / 1.26, 0.0, 1.0);
    let Hm = normalize(V + moonDir);
    let moonSpec = pow(max(0.0, dot(N, Hm)), 38.0) * (1.0 - roughness) * 0.16 * max(0.0, rawM);
    direct += ((albedo / PI) * wrapNdl * 0.85 + vec3<f32>(moonSpec)) * frame.moonColorNight.rgb * moonInt;
  }

  let skyUp = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb, 2.2);
  let skyH = clampPeak(textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb, 2.2);
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let goldenSil = mix(1.0, 0.32, golden);
  let sandBounce = vec3<f32>(0.24, 0.20, 0.15) * (sunInt * 0.026 + 0.004) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0) * goldenSil;
  let crownAo = mix(0.28, 1.0, smoothstep(0.0, 0.42, in.params.z));
  var color = direct + albedo * (skyIrrad * 0.19 * goldenSil + sandBounce) * crownAo;

  // Crisp cool blue-sky waxy cuticle specular by day + subtle moonlit upper-frond glint at night (no chalky pale undersides!)
  let ndv = max(0.001, dot(N, V));
  let fres = 0.018 + 0.115 * pow(1.0 - ndv, 4.0);
  color += clampPeak(skyUp, 1.6) * fres * (1.0 - roughness) * 0.28 * crownAo * mix(1.0, 0.45, golden) * (1.0 - night * 0.65);
  color += vec3<f32>(0.42, 0.66, 1.05) * pow(1.0 - ndv, 4.0) * max(0.0, dot(N, moonDir)) * 0.009 * night * crownAo;

  // Natural Purkinje scotopic night shift keeping deep velvety palm silhouettes with crisp moonlit leaflet edges!
  color = applyNightPurkinje(color, night) * mix(1.0, 0.56, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeRaw = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let hazeSky = clampPeak(hazeRaw, 1.45);
  let fog = clamp(1.0 - exp(-max(0.0, camDist - 42.0) * 0.00044), 0.0, 0.80);
  color = mix(color, hazeSky, fog);

  // Smooth anti-aliased leaflet silhouette reduces comb-like HDR moire against bright twilight sky!
  let sharpAlpha = clamp((albedoAlpha.a - 0.40) / max(0.10, fwidth(albedoAlpha.a) * 1.45) + 0.5, 0.0, 1.0);
  if (in.clipPlane < 0.0 || albedoAlpha.a < 0.30) {
    discard;
  }
  return vec4<f32>(max(color, vec3<f32>(0.0)), sharpAlpha);
}
