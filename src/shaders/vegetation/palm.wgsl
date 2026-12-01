// Coconut Palm Trunks, Coconuts & Backlit SSS Arched Fronds Shader
// Features:
// - GPU-baked fibrous ring-scar bark + green/amber coconuts
// - High-res 1024x512 leaflet frond atlas with 4x MSAA alpha-to-coverage
// - Hierarchical trade-wind trunk sway + frond bob + leaflet flutter
// - Strong warm yellow-green backlit subsurface translucency when sun is behind canopy
// - 2-Cascade directional shadows + Hillaire sky IBL + aerial perspective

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
  @location(3) params: vec4<f32>, // x=windWeight, y=windPhase, z=matOrU, w=colorVar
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
  // Gentle continuous tropical ocean trade breeze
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

fn sampleShadow(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
  let clip = frame.shadowViewProj0 * vec4<f32>(wp + wn * 0.06, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  let texel = 1.2 / 2048.0;
  var s = 0.0;
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, 0, ndc.z - frame.terrainBounds.w);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(texel, texel), 0, ndc.z - frame.terrainBounds.w);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(texel, texel), 0, ndc.z - frame.terrainBounds.w);
  return s / 3.0;
}

@fragment
fn fs_palm_wood(in: PalmVsOut) -> @location(0) vec4<f32> {
  let barkSample = textureSample(palmBarkTex, repeatSampler, in.uv);

  let wp = in.worldPos;
  let baseN = normalize(in.worldNormal);
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);

  let matType = in.params.z; // 0 = bark, 1 = fibrous crown, 2 = coconut
  let cVar = in.params.w;

  // Sun-bleached tropical coastal palm bark (silvery driftwood gray-tan + dark ring crevices)
  let barkDark = vec3<f32>(0.11, 0.088, 0.068);
  let barkLight = mix(vec3<f32>(0.34, 0.28, 0.22), vec3<f32>(0.42, 0.36, 0.30), cVar);
  var albedo = mix(barkDark, barkLight, barkSample.b * 0.72 + barkSample.a * 0.28);
  var roughness = 0.86 - barkSample.b * 0.14;

  if (matType > 1.5) {
    // Glossy green-to-golden coconuts nestled under the fronds!
    let youngGreen = vec3<f32>(0.16, 0.28, 0.045);
    let ripeAmber = vec3<f32>(0.34, 0.20, 0.045);
    albedo = mix(youngGreen, ripeAmber, cVar) * (0.82 + 0.18 * barkSample.a);
    roughness = 0.34;
  } else if (matType > 0.5) {
    // Fibrous dark brown woven crown sheath
    albedo = vec3<f32>(0.12, 0.075, 0.038) * (0.7 + 0.4 * barkSample.b);
    roughness = 0.92;
  }

  let bumpX = (barkSample.r * 2.0 - 1.0) * 0.32;
  let bumpY = (barkSample.g * 2.0 - 1.0) * 0.32;
  let N = normalize(baseN + vec3<f32>(bumpX, bumpY * 0.4, bumpY));

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let shadow = sampleShadow(wp, baseN);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    let H = normalize(V + sunDir);
    let spec = pow(max(0.0, dot(N, H)), mix(12.0, 48.0, 1.0 - roughness)) * (1.0 - roughness) * 0.25;
    direct += (albedo / PI + vec3<f32>(spec)) * frame.sunColorInt.rgb * sunInt * ndl * shadow;
  }
  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    direct += (albedo / PI) * frame.moonColorNight.rgb * moonInt * ndl * shadow;
  }

  let skyUp = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyH = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb;
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.42, 0.38, 0.31) * (sunInt * 0.06 + 0.01) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
  let ao = 0.58 + 0.42 * barkSample.b;
  var color = direct + albedo * (skyIrrad * 0.38 + sandBounce) * ao;

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00072), 0.0, 0.85);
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
  // Sample leaflet atlas BEFORE any discard so WGSL uniformity is 100% valid
  let albedoAlpha = textureSample(palmFrondAlbedoTex, clampSampler, in.uv);
  let normSss = textureSample(palmFrondNormalTex, clampSampler, in.uv);

  let wp = in.worldPos;
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);

  // Flip normal cleanly for double-sided translucent palm fronds
  let baseN = normalize(select(-in.worldNormal, in.worldNormal, isFront));
  let tn = (normSss.xy * 2.0 - 1.0) * 0.38;
  let N = normalize(baseN + vec3<f32>(tn.x, tn.y * 0.35, tn.y));

  // Subtle organic frond-to-frond emerald/sun-kissed golden-green variety
  let tint = mix(vec3<f32>(0.82, 0.96, 0.78), vec3<f32>(1.18, 1.08, 0.82), in.params.w);
  let albedo = albedoAlpha.rgb * tint;
  let sssThickness = normSss.b;
  let roughness = normSss.a;

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let shadow = sampleShadow(wp, baseN);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    // Wrap diffuse softens thin palm leaflet shading
    let rawNdl = dot(N, sunDir);
    let wrapNdl = clamp((rawNdl + 0.25) / 1.25, 0.0, 1.0);
    let H = normalize(V + sunDir);
    // Waxy coconut-frond cuticular sheen catching sunlight!
    let spec = pow(max(0.0, dot(N, H)), 38.0) * (1.0 - roughness) * 0.42 * max(0.0, rawNdl);

    // Rich warm emerald-chartreuse backlit subsurface translucency!
    let backDir = normalize(sunDir + N * 0.32);
    let backLight = pow(clamp(dot(V, -backDir), 0.0, 1.0), 3.2);
    let sssCol = albedo * vec3<f32>(1.55, 1.95, 0.55);
    let sss = sssCol * (backLight * 1.15 + max(0.0, -rawNdl) * 0.28) * sssThickness;

    let effShadow = mix(0.35, 1.0, shadow);
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec) + sss) * frame.sunColorInt.rgb * sunInt * effShadow;
  }

  if (moonInt > 0.001) {
    let wrapNdl = clamp((dot(N, moonDir) + 0.3) / 1.3, 0.0, 1.0);
    direct += (albedo / PI) * frame.moonColorNight.rgb * moonInt * wrapNdl;
  }

  let skyUp = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyH = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb;
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.42, 0.38, 0.30) * (sunInt * 0.075 + 0.01) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
  // Subtle crown center AO darkening near rachis stem base (u -> 0)
  let crownAo = mix(0.45, 1.0, smoothstep(0.0, 0.32, in.params.z));
  var color = direct + albedo * (skyIrrad * 0.46 + sandBounce) * crownAo;

  // Glossy cuticular sky Fresnel highlight on waxy green palm leaflets
  let ndv = max(0.001, dot(N, V));
  let fres = 0.03 + 0.32 * pow(1.0 - ndv, 4.0);
  color += skyUp * fres * (1.0 - roughness) * 0.35 * crownAo;

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00072), 0.0, 0.85);
  color = mix(color, hazeSky, fog);

  // Alpha sharpening for crisp MSAA alpha-to-coverage palm leaflets
  let sharpAlpha = clamp((albedoAlpha.a - 0.32) / max(0.08, fwidth(albedoAlpha.a)) + 0.5, 0.0, 1.0);
  if (in.clipPlane < 0.0 || albedoAlpha.a < 0.22) {
    discard;
  }
  return vec4<f32>(max(color, vec3<f32>(0.0)), sharpAlpha);
}
