// Grounded Tropical Flowers, Woody Shrubs, Driftwood & Coastal Foliage Shader
// Includes Purkinje night desaturation, velvety petal SSS, glossy waxy leaves,
// subtle vein micro-texture, and smooth CSM shadows.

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
@group(0) @binding(2) var shadowSampler: sampler_comparison;
@group(0) @binding(3) var skyViewLut: texture_2d<f32>;
@group(0) @binding(4) var skyReflLut: texture_2d<f32>;
@group(0) @binding(5) var shadowMapArray: texture_depth_2d_array;

struct FlowerVsIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) colorSss: vec4<f32>,
  @location(3) params: vec4<f32>,
};

struct FlowerVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) colorSss: vec4<f32>,
  @location(3) params: vec4<f32>,
  @location(4) clipPlane: f32,
};

fn buildFlowerVs(in: FlowerVsIn, useRefl: bool) -> FlowerVsOut {
  let t = frame.cameraPosTime.w;
  let wDir = frame.windParams.xy;
  let sway = (sin(t * 2.1 + in.params.z) * 0.07 + sin(t * 3.7 + in.params.z * 1.6) * 0.03) * in.params.y;
  let wp = in.pos + vec3<f32>(wDir.x * sway, sway * 0.22, wDir.y * sway);

  var vp = frame.viewProj;
  if (useRefl) {
    vp = frame.reflViewProj;
  }

  var out: FlowerVsOut;
  out.pos = vp * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = normalize(in.normal);
  out.colorSss = in.colorSss;
  out.params = in.params;
  out.clipPlane = select(1.0, wp.y + 0.05, useRefl);
  return out;
}

@vertex
fn vs_flower(in: FlowerVsIn) -> FlowerVsOut {
  return buildFlowerVs(in, false);
}

@vertex
fn vs_flower_refl(in: FlowerVsIn) -> FlowerVsOut {
  return buildFlowerVs(in, true);
}

fn dirToSkyUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let az = atan2(d.x, -d.z);
  let u = az / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

fn applyNightPurkinje(col: vec3<f32>, night: f32) -> vec3<f32> {
  let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
  let scotopic = vec3<f32>(lum * 0.70, lum * 0.86, lum * 1.18);
  return mix(col, scotopic, night * 0.82);
}

fn sampleShadow(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
  let clip = frame.shadowViewProj0 * vec4<f32>(wp + wn * 0.025, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  let texel = 1.2 / 2048.0;
  let bias = 0.0005;
  var s = 0.0;
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(texel, texel), 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(texel, texel), 0, ndc.z - bias);
  return s / 3.0;
}

@fragment
fn fs_flower(
  in: FlowerVsOut,
  @builtin(front_facing) isFront: bool
) -> @location(0) vec4<f32> {
  if (in.clipPlane < 0.0) {
    discard;
  }

  let wp = in.worldPos;
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);
  let baseN = normalize(select(-in.worldNormal, in.worldNormal, isFront));

  // Procedural botanical feather-vein & silky petal micro-rib relief!
  let veinWave = sin(wp.x * 46.0 + wp.z * 38.0 + wp.y * 64.0) * 0.5 + 0.5;
  let fineVein = sin(wp.x * 118.0 - wp.z * 96.0 + wp.y * 130.0);
  let veinRelief = (veinWave - 0.5) * 0.16 + fineVein * 0.05;
  let N = normalize(baseN + vec3<f32>(veinRelief, 0.0, veinRelief * 0.7) * (1.0 - smoothstep(6.0, 26.0, camDist)));

  let macroVar = 0.86 + 0.14 * sin(wp.x * 2.9 - wp.z * 3.4 + wp.y * 4.7);
  let veinTint = 0.92 + 0.14 * veinWave;
  let albedo = in.colorSss.rgb * veinTint * macroVar;
  let sssWeight = in.colorSss.a;
  let roughness = in.params.x;
  let sheen = in.params.w;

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
    let wrapNdl = clamp((rawNdl + 0.22) / 1.22, 0.0, 1.0);
    let H = normalize(V + sunDir);
    // Crisp glossy waxy cuticle specular glints (F0 ~ 0.045 dielectric — realistic tropical shine!)
    let specPower = mix(36.0, 118.0, 1.0 - roughness);
    let spec = pow(max(0.0, dot(N, H)), specPower) * sheen * 0.068 * max(0.0, rawNdl);

    // Vivid sunlit translucency! Ignites leaves & silky hibiscus petals with warm amber/emerald
    // backlit glow during golden hour, sunrise, and sunset (fixes golden-hour disconnect!)
    let backDir = normalize(sunDir + N * 0.24);
    let backGlow = pow(clamp(dot(V, -backDir), 0.0, 1.0), 2.8);
    let sssWarm = mix(vec3<f32>(1.15, 1.35, 0.75), vec3<f32>(1.95, 1.45, 0.45), golden);
    let sssBoost = mix(1.0, 2.2, golden);
    let sss = albedo * sssWarm * (backGlow * 1.15 * sssBoost + max(0.0, -rawNdl) * 0.30) * sssWeight;

    let effShadow = mix(0.12, 1.0, shadow);
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec) + sss) * frame.sunColorInt.rgb * sunInt * effShadow;
  }

  if (moonInt > 0.001) {
    let rawNdl = dot(N, moonDir);
    let wrapNdl = clamp((rawNdl + 0.28) / 1.28, 0.0, 1.0);
    let H = normalize(V + moonDir);
    let moonSpec = pow(max(0.0, dot(N, H)), 42.0) * sheen * 0.14 * max(0.0, rawNdl);
    direct += ((albedo / PI) * wrapNdl * 0.85 + vec3<f32>(moonSpec)) * frame.moonColorNight.rgb * moonInt;
  }

  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyHRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb;
  let skyUp = min(skyUpRaw, vec3<f32>(2.2));
  let skyH = min(skyHRaw, vec3<f32>(2.2));
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.24, 0.21, 0.16) * (sunInt * 0.028 + 0.004) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
  let bushAo = mix(0.48, 1.0, smoothstep(0.0, 0.11, in.params.y));
  var color = direct + albedo * (skyIrrad * 0.18 + sandBounce) * bushAo;

  // Delicate crisp waxy cuticle Fresnel rim (plus cool silvery moonlight rim at night so leaves aren't black cutouts!)
  let ndv = max(0.001, dot(N, V));
  let fres = pow(1.0 - ndv, 4.4) * sheen;
  let dayRim = min(skyUp, vec3<f32>(1.2)) * fres * 0.055 * (1.0 - night);
  let nightRim = frame.moonColorNight.rgb * fres * 0.032 * night;
  color += (dayRim + nightRim) * bushAo;

  // Purkinje night desaturation (keeps subtle moonlight silhouette readability!)
  color = applyNightPurkinje(color, night) * mix(1.0, 0.72, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00068), 0.0, 0.85);
  color = mix(color, hazeSky, fog);

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
