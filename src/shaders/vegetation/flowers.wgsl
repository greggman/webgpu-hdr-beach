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
  @location(0) @interpolate(perspective, centroid) worldPos: vec3<f32>,
  @location(1) @interpolate(perspective, centroid) worldNormal: vec3<f32>,
  @location(2) @interpolate(perspective, centroid) colorSss: vec4<f32>,
  @location(3) @interpolate(perspective, centroid) params: vec4<f32>,
  @location(4) @interpolate(perspective, centroid) uv: vec2<f32>,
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
  let texel = 1.2 / 4096.0;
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
  let wnLen = dot(in.worldNormal, in.worldNormal);
  let safeWn = select(vec3<f32>(0.0, 1.0, 0.0), in.worldNormal / sqrt(wnLen), wnLen > 1e-6);
  let baseN = select(-safeWn, safeWn, isFront);

  let rawU = in.uv.x;
  let isBotanical = rawU >= 0.0;
  let isDriftwood = rawU <= -1.5;
  let u = select(clamp(rawU, -8.0, 0.0), clamp(rawU, 0.0, 1.0), isBotanical);
  let v = clamp(in.uv.y, -1.0, 1.0);
  let absV = abs(v);
  let sssWeight = clamp(in.colorSss.a, 0.0, 1.0);
  let isPetal = isBotanical && sssWeight >= 0.70;
  let isFern = isBotanical && sssWeight >= 0.57 && sssWeight < 0.70;
  let isLeaf = isBotanical && !isPetal && !isFern;

  var albedo = clamp(in.colorSss.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  var roughness = clamp(in.params.x, 0.16, 0.98);
  let sheen = clamp(in.params.w, 0.0, 1.0);
  var nPerturb = vec3<f32>(0.0);

  // Compute screen-space UV derivatives before any alpha cutout discard (100% WGSL uniform!)
  let dp1 = dpdx(wp);
  let dp2 = dpdy(wp);
  let duv1 = dpdx(in.uv);
  let duv2 = dpdy(in.uv);

  // Procedural botanical alpha silhouette cutout (all smoothsteps strictly low < high -> ZERO WGSL UB!):
  if (isLeaf && sheen > 0.45) {
    let toothZone = smoothstep(0.20, 0.36, u) * (1.0 - smoothstep(0.76, 0.96, u));
    let sawTooth = 0.5 + 0.5 * sin(u * 42.0 + in.params.z);
    let serrateEdge = 1.0 - (0.14 * sawTooth + 0.02) * toothZone;
    if (absV > serrateEdge) {
      discard;
    }
  } else if (isFern) {
    let rachis = absV < mix(0.11, 0.03, u);
    let sweep = absV * 0.16;
    let pinnaPhase = fract((u - sweep) * 18.0);
    let pinnaLocal = abs(pinnaPhase - 0.5) * 2.0;
    let pinnaEnv = smoothstep(0.04, 0.18, u) * (1.0 - smoothstep(0.88, 1.0, u));
    let pinnaW = mix(0.76, 0.12, pow(absV, 1.15)) * pinnaEnv;
    if (!rachis && pinnaLocal > pinnaW) {
      discard;
    }
  }

  let detailFade = 1.0 - smoothstep(5.5, 28.0, camDist);

  // Safe local surface tangent frame from UV derivatives (enabled for botanical blades AND fibrous driftwood!)
  let uvDet = duv1.x * duv2.y - duv1.y * duv2.x;
  let validTbn = (isBotanical || isDriftwood) && abs(uvDet) > 1e-6;
  let invDet = select(0.0, 1.0 / uvDet, validTbn);
  let rawT = (dp1 * duv2.y - dp2 * duv1.y) * invDet;
  let rawB = (-dp1 * duv2.x + dp2 * duv1.x) * invDet;
  let tLen = length(rawT);
  let bLen = length(rawB);
  let surfT = select(vec3<f32>(1.0, 0.0, 0.0), rawT / max(1e-5, tLen), validTbn && tLen > 1e-5);
  let surfB = select(vec3<f32>(0.0, 0.0, 1.0), rawB / max(1e-5, bLen), validTbn && bLen > 1e-5);
  let tbnWeight = select(0.0, detailFade, validTbn && tLen > 1e-5 && bLen > 1e-5);

  if (isLeaf || isFern) {
    // Organic curving pinnate tropical leaf venation (strict low < high smoothstep -> ZERO UB!)
    let midrib = exp(-absV * 19.0) * (1.0 - smoothstep(0.06, 1.0, u));
    let curvedArc = u * 1.15 - pow(absV, 1.38) * 0.54;
    let veinPhase = curvedArc * 30.0 + sin(u * 6.0) * 0.6;
    let latVein = pow(max(0.0, sin(veinPhase)), 4.0) * smoothstep(0.05, 0.22, absV) * (1.0 - smoothstep(0.16, 0.96, absV));
    let fineNet = sin(u * 85.0) * sin(absV * 48.0) * 0.5 + 0.5;
    let midSlope = sign(v) * exp(-absV * 14.0) * 0.34;
    let veinSlope = cos(veinPhase) * 0.20 * smoothstep(0.05, 0.24, absV);
    nPerturb = (surfT * veinSlope * 0.60 + surfB * (midSlope + veinSlope * 0.80)) * tbnWeight;

    // Lift tropical foliage to vibrant glossy mid-emerald (eliminates crushed dark-black leaves in 02/04/07!)
    let macroVar = 0.88 + 0.20 * sin(wp.x * 2.7 - wp.z * 3.1 + wp.y * 4.3);
    albedo = min(albedo * 1.42, vec3<f32>(0.55));
    let veinCol = albedo * vec3<f32>(1.55, 1.90, 0.78) + vec3<f32>(0.016, 0.042, 0.006);
    albedo = albedo * macroVar * mix(0.86, 1.10, fineNet * 0.28 + (1.0 - absV) * 0.30);
    albedo = mix(albedo, veinCol, clamp(midrib * 0.54 + latVein * 0.38, 0.0, 0.68));
    roughness = clamp(roughness - (1.0 - latVein) * 0.08 + midrib * 0.08, 0.20, 0.48);
  } else if (isPetal) {
    let fanAng = atan2(v * 0.85, u + 0.22);
    let radRib = sin(fanAng * 28.0 + u * 2.0);
    let silkMicro = sin(fanAng * 76.0 - u * 4.5);
    let ribGrad = (cos(fanAng * 28.0 + u * 2.0) * 0.18 + silkMicro * 0.06) * tbnWeight;
    nPerturb = surfB * ribGrad + surfT * (ribGrad * 0.24);
    let throatVelvet = smoothstep(0.0, 0.34, u);
    let rimLighten = smoothstep(0.48, 1.0, u);
    let throatCol = vec3<f32>(0.18, 0.006, 0.014);
    albedo = mix(throatCol, albedo * 1.42, throatVelvet) * (0.94 + 0.06 * radRib);
    albedo = mix(albedo, min(albedo * 1.38 + vec3<f32>(0.045), vec3<f32>(0.96)), rimLighten * 0.44);
    roughness = clamp(roughness + (1.0 - throatVelvet) * 0.20, 0.26, 0.64);
  } else if (isDriftwood) {
    // Deeply weathered, sun-cracked coastal driftwood (high-contrast bleached ridges + deep dark longitudinal fissures!)
    let logT = -u - 2.0;
    let warpGrain = sin(logT * 4.8 + v * 3.4) * 0.16 + sin(logT * 11.2 - v * 5.6) * 0.06;
    let crackPhase = (v + warpGrain) * 28.0;
    let deepSplit = smoothstep(0.68, 0.94, abs(sin(crackPhase * 0.5 + sin(logT * 3.1))));
    let medSplit = smoothstep(0.74, 0.96, abs(sin(crackPhase * 1.25 - logT * 2.4)));
    let fineFiber = sin((v + warpGrain * 0.7) * 110.0 + logT * 7.5) * 0.5 + 0.5;
    let knotCheck = sin(logT * 16.0 + v * 10.0) * 0.5 + 0.5;
    let barkGrad = (cos(crackPhase * 0.5 + sin(logT * 3.1)) * 0.78 + (fineFiber - 0.5) * 0.58) * tbnWeight;
    nPerturb = surfB * barkGrad + surfT * ((knotCheck - 0.5) * 0.28 * tbnWeight);

    let sunBleach = smoothstep(-0.18, 0.65, baseN.y);
    let silverWood = vec3<f32>(0.62, 0.56, 0.47);
    let dampUmber = vec3<f32>(0.18, 0.145, 0.115);
    albedo = mix(dampUmber, silverWood, sunBleach) * mix(0.76, 1.16, fineFiber * 0.60 + knotCheck * 0.40);
    albedo = mix(albedo, vec3<f32>(0.045, 0.036, 0.028), clamp(deepSplit * 0.88 + medSplit * 0.52, 0.0, 0.92));
    roughness = clamp(0.92 + deepSplit * 0.06 - fineFiber * 0.04, 0.88, 0.98);
  } else {
    let grain = 0.76 + 0.24 * sin(wp.x * 24.0 + wp.y * 40.0 + wp.z * 28.0);
    let micro = 0.88 + 0.12 * cos(wp.x * 74.0 - wp.z * 62.0 + wp.y * 52.0);
    albedo *= grain * micro;
  }

  let nRaw = baseN + clamp(nPerturb, vec3<f32>(-0.85), vec3<f32>(0.85));
  let nLen = dot(nRaw, nRaw);
  let N = select(baseN, nRaw / sqrt(nLen), nLen > 1e-5);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;
  let golden = frame.exposureParams.y;
  let shadow = sampleShadow(wp, baseN);
  let ndv = max(0.001, dot(N, V));

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let rawNdl = dot(N, sunDir);
    // In backlit golden hour / sunset, remove artificial front-lit wrap so shadow-facing
    // foreground blooms drop naturally into deep twilight silhouette matching the volcanic rocks beside them!
    let wrapAmt = mix(0.14, 0.0, golden);
    let wrapNdl = clamp((rawNdl + wrapAmt) / (1.0 + wrapAmt), 0.0, 1.0);
    let hRaw = V + sunDir;
    let hLen = dot(hRaw, hRaw);
    let H = select(N, hRaw / sqrt(hLen), hLen > 1e-5);
    let ndh = max(0.0, dot(N, H));
    // Crisp glossy tropical leaf cuticle specular (safe roughness floor + energy clamp -> ZERO fireflies!)
    let coatRough = select(max(0.22, roughness), max(0.32, roughness), isPetal);
    let a = coatRough * coatRough;
    let a2 = a * a;
    let dDenom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ggxD = a2 / max(1e-4, PI * dDenom * dDenom);
    let fresH = 0.042 + 0.958 * pow(1.0 - max(0.0, dot(V, H)), 5.0);
    let coatScale = select(0.56, 0.14, isPetal);
    let spec = min(ggxD * fresH * sheen * coatScale, mix(1.25, 0.40, golden)) * max(0.0, rawNdl);

    // Rich sunlit thin-leaf chartreuse-emerald & glowing translucent silk hibiscus petal underside SSS!
    let sunAbove = smoothstep(0.025, 0.16, sunDir.y);
    let backDir = normalize(sunDir + N * 0.24);
    let backGlow = pow(clamp(dot(V, -backDir), 0.0, 1.0), 3.0);
    let sssDayCol = select(vec3<f32>(1.45, 2.05, 0.45), vec3<f32>(2.25, 1.48, 0.85), isPetal);
    let sssWarm = mix(sssDayCol, vec3<f32>(1.85, 0.88, 0.18), golden);
    let thinEdge = select(0.46 + 0.54 * absV, smoothstep(0.20, 0.95, u), isPetal);
    let rimGate = mix(1.0, pow(1.0 - ndv, 1.55) * 1.40, golden);
    let petalDayBoost = select(1.0, 1.85, isPetal);
    let sss = (albedo / PI) * sssWarm * (backGlow * 1.15 + max(0.0, -rawNdl) * select(0.26, 0.62, isPetal)) * sssWeight * thinEdge * rimGate * sunAbove * mix(petalDayBoost, 1.0, golden);

    // Strict backlit twilight attenuation on foreground flowers matches dark volcanic boulders beside them in 04!
    let isBacklit = smoothstep(-0.24, 0.46, dot(V, -sunDir));
    let goldenBackDim = mix(1.0, 0.032, golden * isBacklit);
    let effShadow = mix(0.012, 1.0, shadow) * goldenBackDim;
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec)) * frame.sunColorInt.rgb * sunInt * effShadow;
    let sssGate = smoothstep(0.24, 0.78, shadow) * mix(1.0, 0.22, golden * isBacklit);
    direct += sss * frame.sunColorInt.rgb * sunInt * sssGate;
  }

  if (moonInt > 0.001) {
    let rawNdl = dot(N, moonDir);
    let wrapNdl = clamp((rawNdl + 0.18) / 1.18, 0.0, 1.0);
    let hmRaw = V + moonDir;
    let hmLen = dot(hmRaw, hmRaw);
    let H = select(N, hmRaw / sqrt(hmLen), hmLen > 1e-5);
    let ndh = max(0.0, dot(N, H));
    // Sculptural silver-blue moonlight cuticle specular on waxy tropical leaves (lifts crushed black 06-night silhouettes!)
    let moonSpec = pow(ndh, mix(24.0, 68.0, 1.0 - roughness)) * sheen * 0.11 * max(0.0, rawNdl);
    direct += ((albedo / PI) * wrapNdl * 0.46 + vec3<f32>(moonSpec)) * frame.moonColorNight.rgb * moonInt * shadow;
  }

  // Balanced hemisphere ambient (warm mauve-taupe at twilight; rich cool moonlit cerulean-teal at night!)
  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.90, -0.44)), 0.0).rgb;
  let skyHRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb;
  let skyUp = select(skyUpRaw, skyUpRaw * (2.0 / max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b))), max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b)) > 2.0);
  let skyH = select(skyHRaw, skyHRaw * (2.0 / max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b))), max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b)) > 2.0);

  let twilightFill = mix(skyH, skyUp, 0.35) * mix(vec3<f32>(1.0), vec3<f32>(1.02, 0.90, 0.96), golden);
  let skyIrrad = mix(skyH, twilightFill, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.26, 0.22, 0.17) * (sunInt * 0.024 + 0.002) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0) * mix(1.0, 0.45, golden) * (1.0 - night);
  let bushAo = mix(0.34, 1.0, smoothstep(0.0, 0.14, in.params.y));
  let iblScale = mix(mix(0.30, 0.032, golden), 0.088, night);
  var color = direct + albedo * (skyIrrad * iblScale + sandBounce) * bushAo;

  // Glossy waxy tropical leaf cuticle sky highlights by day; cool sapphire-silver moonlight sheen at night!
  let R = reflect(-V, N);
  let envRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(R.x, max(0.04, R.y), R.z))), 0.0).rgb;
  let envPeak = max(envRaw.r, max(envRaw.g, envRaw.b));
  let envClamped = select(envRaw, envRaw * (2.2 / envPeak), envPeak > 2.2);
  let envLum = dot(envClamped, vec3<f32>(0.2126, 0.7152, 0.0722));
  let envRefl = mix(envClamped, vec3<f32>(envLum), 0.36);
  let skyFace = smoothstep(-0.1, 0.55, R.y);
  let coatF = (0.026 + 0.36 * pow(1.0 - ndv, 4.2)) * sheen * (1.0 - roughness * 0.52) * skyFace;
  let dayRim = envRefl * coatF * select(0.54, 0.16, isPetal) * (1.0 - night) * mix(1.0, 0.32, golden);
  // Rich sapphire-silver lunar sheen on upward waxy leaf curves (sculpts 06-night foliage without chalky outlines!)
  let nightRim = vec3<f32>(0.42, 0.66, 1.05) * pow(1.0 - ndv, 3.8) * sheen * select(0.015, 0.007, isPetal) * night * skyFace;
  let nightLift = vec3<f32>(0.0012, 0.0024, 0.0048) * (0.40 + 0.60 * skyFace) * night;
  color += (dayRim + nightRim + nightLift) * bushAo;

  // Deep velvety moonlit sapphire-emerald foliage readability at night
  color = applyNightPurkinje(color, night) * mix(1.0, 0.48, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00058), 0.0, 0.82);
  color = mix(color, hazeSky, fog);

  // Energy-conserving safety cap guarantees ZERO single-pixel foliage specular fireflies (>10x linear)!
  let colPeak = max(color.r, max(color.g, color.b));
  color = select(color, color * (10.0 / colPeak), colPeak > 10.0);
  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
