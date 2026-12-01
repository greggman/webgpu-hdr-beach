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
  @location(4) uv: vec2<f32>,
};

struct FlowerVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) colorSss: vec4<f32>,
  @location(3) params: vec4<f32>,
  @location(4) uv: vec2<f32>,
  @location(5) clipPlane: f32,
};

fn buildFlowerVs(in: FlowerVsIn, useRefl: bool) -> FlowerVsOut {
  let t = frame.cameraPosTime.w;
  let wDir = frame.windParams.xy;
  let sway = (sin(t * 2.1 + in.params.z) * 0.065 + sin(t * 3.7 + in.params.z * 1.6) * 0.025) * in.params.y;
  let wp = in.pos + vec3<f32>(wDir.x * sway, sway * 0.20, wDir.y * sway);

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
  out.uv = in.uv;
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

  let u = in.uv.x;
  let v = in.uv.y;
  let absV = abs(v);
  let sssWeight = in.colorSss.a;
  let isBotanical = u >= 0.0;
  let isPetal = isBotanical && sssWeight >= 0.64;

  var albedo = in.colorSss.rgb;
  var roughness = in.params.x;
  let sheen = in.params.w;
  var nPerturb = vec3<f32>(0.0);

  let detailFade = 1.0 - smoothstep(4.5, 24.0, camDist);

  // Safe local surface tangent frame from UV derivatives (falls back cleanly at grazing edges)
  let dp1 = dpdx(wp);
  let dp2 = dpdy(wp);
  let duv1 = dpdx(in.uv);
  let duv2 = dpdy(in.uv);
  let uvDet = duv1.x * duv2.y - duv1.y * duv2.x;
  let validTbn = isBotanical && abs(uvDet) > 1e-6;
  let invDet = select(0.0, 1.0 / uvDet, validTbn);
  let rawT = (dp1 * duv2.y - dp2 * duv1.y) * invDet;
  let rawB = (-dp1 * duv2.x + dp2 * duv1.x) * invDet;
  let tLen = length(rawT);
  let bLen = length(rawB);
  let surfT = select(vec3<f32>(1.0, 0.0, 0.0), rawT / max(1e-5, tLen), validTbn && tLen > 1e-5);
  let surfB = select(vec3<f32>(0.0, 0.0, 1.0), rawB / max(1e-5, bLen), validTbn && bLen > 1e-5);
  let tbnWeight = select(0.0, detailFade, validTbn && tLen > 1e-5 && bLen > 1e-5);

  if (isBotanical && !isPetal) {
    // True UV-driven tropical hibiscus leaf venation: recessed central midrib + pinnate lateral veins!
    let midrib = exp(-absV * 20.0) * smoothstep(1.0, 0.08, u);
    let veinPhase = (u * 1.15 - absV * 0.48) * 34.0;
    let latVein = pow(max(0.0, sin(veinPhase)), 5.0) * smoothstep(0.05, 0.18, absV) * smoothstep(0.98, 0.18, absV);
    let midSlope = sign(v) * exp(-absV * 14.0) * 0.30;
    let veinSlope = cos(veinPhase) * 0.16 * smoothstep(0.05, 0.22, absV);
    nPerturb = (surfT * veinSlope * 0.65 + surfB * (midSlope + veinSlope * 0.85)) * tbnWeight;

    // Biological chlorophyll modulation: brighter sunlit veins & gently darker waxy lamina hollows
    let macroVar = 0.88 + 0.12 * sin(wp.x * 2.7 - wp.z * 3.1 + wp.y * 4.3);
    albedo = albedo * macroVar * (0.92 + 0.18 * latVein);
    albedo = mix(albedo, albedo * vec3<f32>(1.32, 1.44, 0.84) + vec3<f32>(0.008, 0.022, 0.004), midrib * 0.58);
    // Glossy waxy tropical cuticle: slicker over curved lamina, slightly rougher along fibrous midrib
    roughness = clamp(roughness - (1.0 - latVein) * 0.07 + midrib * 0.10, 0.20, 0.58);
  } else if (isPetal) {
    // True radial silk striations fanning out from velvet petal throat (u=0, v=0)!
    let fanAng = atan2(v * 0.85, u + 0.22);
    let radRib = sin(fanAng * 28.0 + u * 2.0);
    let silkMicro = sin(fanAng * 72.0 - u * 5.0);
    let ribGrad = (cos(fanAng * 28.0 + u * 2.0) * 0.15 + silkMicro * 0.04) * tbnWeight;
    nPerturb = surfB * ribGrad + surfT * (ribGrad * 0.22);
    // Deep velvety ruby/burgundy throat near u=0 -> rich silky translucent outer rim near u=1
    let throatVelvet = smoothstep(0.0, 0.36, u);
    let rimLighten = smoothstep(0.62, 1.0, u);
    albedo = albedo * mix(0.36, 1.05, throatVelvet) * (0.94 + 0.07 * radRib);
    albedo = mix(albedo, min(albedo * 1.16 + vec3<f32>(0.018), vec3<f32>(0.76)), rimLighten * 0.26);
    roughness = clamp(roughness + (1.0 - throatVelvet) * 0.20, 0.34, 0.72);
  } else {
    // Organic gnarled driftwood bark grain & craggy volcanic/coral micro-pitting
    let grain = 0.84 + 0.16 * sin(wp.x * 26.0 + wp.y * 42.0 + wp.z * 31.0);
    let micro = 0.92 + 0.08 * cos(wp.x * 78.0 - wp.z * 64.0 + wp.y * 55.0);
    albedo *= grain * micro;
  }

  let N = normalize(baseN + nPerturb);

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
    // Crisp glossy waxy cuticle specular glints (F0 ~ 0.045 dielectric — makes curved hibiscus leaves gleam!)
    let specPower = mix(26.0, 118.0, 1.0 - roughness);
    let specScale = select(0.145, 0.055, isPetal);
    let spec = pow(max(0.0, dot(N, H)), specPower) * sheen * specScale * max(0.0, rawNdl);

    // Energy-conserving, STRICTLY SHADOW-GATED backlit SSS!
    // Never leaks into shadowed sunset flowers and never pushes petals > 1.0 HDR!
    let sunAbove = smoothstep(0.015, 0.16, sunDir.y);
    let backDir = normalize(sunDir + N * 0.22);
    let backGlow = pow(clamp(dot(V, -backDir), 0.0, 1.0), 3.2);
    let sssWarm = mix(vec3<f32>(1.10, 1.32, 0.62), vec3<f32>(1.65, 1.05, 0.32), golden);
    let sss = (albedo / PI) * sssWarm * (backGlow * 0.78 + max(0.0, -rawNdl) * 0.22) * sssWeight * sunAbove;

    // Diffuse & spec honor tight CSM shadows; SSS strictly vanishes inside shadow!
    let effShadow = mix(0.08, 1.0, shadow);
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec)) * frame.sunColorInt.rgb * sunInt * effShadow;
    direct += sss * frame.sunColorInt.rgb * sunInt * shadow;
  }

  if (moonInt > 0.001) {
    let rawNdl = dot(N, moonDir);
    let wrapNdl = clamp((rawNdl + 0.18) / 1.18, 0.0, 1.0);
    let H = normalize(V + moonDir);
    // Crisp delicate silvery moonlight cuticle sheen on curved waxy leaf highlights (NEVER chalky diffuse!)
    let moonSpecPower = mix(28.0, 96.0, 1.0 - roughness);
    let moonSpec = pow(max(0.0, dot(N, H)), moonSpecPower) * sheen * 0.052 * max(0.0, rawNdl);
    direct += ((albedo / PI) * wrapNdl * 0.46 + vec3<f32>(moonSpec)) * frame.moonColorNight.rgb * moonInt * shadow;
  }

  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyHRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb;
  let skySunRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(sunDir.x, 0.12, sunDir.z))), 0.0).rgb;
  let skyUp = select(skyUpRaw, skyUpRaw * (2.0 / max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b))), max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b)) > 2.0);
  let skyH = select(skyHRaw, skyHRaw * (2.0 / max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b))), max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b)) > 2.0);
  let skySunSide = select(skySunRaw, skySunRaw * (2.4 / max(skySunRaw.r, max(skySunRaw.g, skySunRaw.b))), max(skySunRaw.r, max(skySunRaw.g, skySunRaw.b)) > 2.4);
  // At golden hour, warm peach-gold horizon bounce harmonizes foreground foliage organically with the glowing sky!
  let warmHemi = mix(skyH, mix(skyH, skySunSide * vec3<f32>(1.15, 0.92, 0.78), 0.42), golden);
  let skyIrrad = mix(warmHemi, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.24, 0.20, 0.15) * (sunInt * 0.025 + 0.002) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
  // Strong basal contact AO darkening where stems/leaves nestle into sand
  let bushAo = mix(0.42, 1.0, smoothstep(0.0, 0.11, in.params.y));
  let iblScale = mix(0.18, 0.11, night);
  var color = direct + albedo * (skyIrrad * iblScale + sandBounce) * bushAo;

  // Glossy dielectric waxy cuticle sky-reflection Fresnel on curved upper leaves!
  let R = reflect(-V, N);
  let envRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(R.x, max(0.04, R.y), R.z))), 0.0).rgb;
  let envPeak = max(envRaw.r, max(envRaw.g, envRaw.b));
  let envRefl = select(envRaw, envRaw * (1.6 / envPeak), envPeak > 1.6);
  let ndv = max(0.001, dot(N, V));
  let fres = (0.018 + 0.16 * pow(1.0 - ndv, 3.8)) * sheen * (1.0 - roughness * 0.62);
  let dayRim = envRefl * fres * select(0.42, 0.14, isPetal) * (1.0 - night);
  let nightRim = frame.moonColorNight.rgb * pow(1.0 - ndv, 3.8) * sheen * 0.0085 * night;
  color += (dayRim + nightRim) * bushAo;

  // Deep velvety midnight-green silhouettes with delicate silver moonlit glints at night (ZERO chalky grey!)
  color = applyNightPurkinje(color, night) * mix(1.0, 0.50, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00058), 0.0, 0.82);
  color = mix(color, hazeSky, fog);

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
