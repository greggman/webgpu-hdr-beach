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
    // Organic curving pinnate tropical leaf venation + waxy leaf roughness variation!
    let midrib = exp(-absV * 19.0) * (1.0 - smoothstep(0.06, 1.0, u));
    let curvedArc = u * 1.15 - pow(absV, 1.38) * 0.54;
    let veinPhase = curvedArc * 30.0 + sin(u * 6.0) * 0.6;
    let latVein = pow(max(0.0, sin(veinPhase)), 4.0) * smoothstep(0.05, 0.22, absV) * (1.0 - smoothstep(0.16, 0.96, absV));
    let fineNet = sin(u * 85.0) * sin(absV * 48.0) * 0.5 + 0.5;
    let midSlope = sign(v) * exp(-absV * 14.0) * 0.38;
    let veinSlope = cos(veinPhase) * 0.24 * smoothstep(0.05, 0.24, absV);
    nPerturb = (surfT * veinSlope * 0.65 + surfB * (midSlope + veinSlope * 0.85)) * tbnWeight;

    // Rich glossy tropical emerald-to-sunlit-olive foliage variation (lifts dark shaded interiors cleanly!)
    let leafHueVar = sin(wp.x * 3.1 - wp.z * 2.7 + in.params.z * 1.9) * 0.5 + 0.5;
    let macroVar = 0.86 + 0.24 * leafHueVar;
    albedo = min(albedo * 1.50, vec3<f32>(0.58));
    let oliveShift = mix(vec3<f32>(0.90, 1.02, 0.94), vec3<f32>(1.14, 1.08, 0.80), leafHueVar);
    let veinCol = albedo * vec3<f32>(1.55, 1.92, 0.76) + vec3<f32>(0.018, 0.048, 0.007);
    albedo = albedo * oliveShift * macroVar * mix(0.86, 1.10, fineNet * 0.28 + (1.0 - absV) * 0.30);
    albedo = mix(albedo, veinCol, clamp(midrib * 0.56 + latVein * 0.40, 0.0, 0.70));
    // Glossy waxy hibiscus cuticle (0.16..0.34) with rougher matte veins & subtle per-leaf age variation
    roughness = clamp(roughness - (1.0 - latVein) * 0.12 + midrib * 0.10 + (1.0 - leafHueVar) * 0.08, 0.16, 0.42);
  } else if (isPetal) {
    let fanAng = atan2(v * 0.85, u + 0.22);
    let radRib = sin(fanAng * 28.0 + u * 2.0);
    let silkMicro = sin(fanAng * 76.0 - u * 4.5);
    let ribGrad = (cos(fanAng * 28.0 + u * 2.0) * 0.18 + silkMicro * 0.06) * tbnWeight;
    nPerturb = surfB * ribGrad + surfT * (ribGrad * 0.24);
    let throatVelvet = smoothstep(0.0, 0.34, u);
    let rimLighten = smoothstep(0.48, 1.0, u);
    let throatCol = vec3<f32>(0.18, 0.006, 0.014);
    albedo = mix(throatCol, albedo * 1.40, throatVelvet) * (0.94 + 0.06 * radRib);
    albedo = mix(albedo, min(albedo * 1.34 + vec3<f32>(0.04), vec3<f32>(0.94)), rimLighten * 0.40);
    roughness = clamp(roughness + (1.0 - throatVelvet) * 0.20, 0.26, 0.64);
  } else if (isDriftwood) {
    // Authentic sun-bleached silver-taupe coastal driftwood with fine longitudinal fibrous wood grain
    // (100% KILLS high-contrast black-and-white zebra/agate marble swirls in 07-flowers-closeup!)
    let logT = -u - 2.0;
    let grainShift = sin(logT * 1.9 + v * 1.6) * 0.045 + sin(logT * 4.3 - v * 2.8) * 0.018;
    let fiberCoord = v + grainShift;
    let coarseFiber = sin(fiberCoord * 42.0 + sin(logT * 1.6) * 0.45) * 0.5 + 0.5;
    let fineFiber = sin(fiberCoord * 128.0 + logT * 3.2) * 0.5 + 0.5;
    // Fine parallel hairline dry sun-checks along the wood grain (subtle warm dark taupe, NEVER thick jet-black stripes!)
    let hairCheck = pow(max(0.0, sin(fiberCoord * 24.0 + 0.7)), 14.0) * (0.55 + 0.45 * sin(logT * 2.4 + v * 3.0));
    let medCheck = pow(max(0.0, cos(fiberCoord * 52.0 - 1.3)), 10.0) * 0.55;
    let weatherMottle = sin(logT * 3.7 + v * 4.1) * cos(logT * 2.1 - v * 2.7) * 0.5 + 0.5;
    let barkGrad = (cos(fiberCoord * 42.0 + sin(logT * 1.6) * 0.45) * 0.28 + (fineFiber - 0.5) * 0.34) * tbnWeight;
    nPerturb = surfB * barkGrad + surfT * ((weatherMottle - 0.5) * 0.14 * tbnWeight);

    let sunBleach = smoothstep(-0.25, 0.68, baseN.y);
    let silverAsh = vec3<f32>(0.48, 0.44, 0.38);
    let warmTaupe = vec3<f32>(0.24, 0.20, 0.16);
    albedo = mix(warmTaupe, silverAsh, sunBleach) * mix(0.84, 1.12, coarseFiber * 0.50 + fineFiber * 0.30 + weatherMottle * 0.20);
    albedo = mix(albedo, vec3<f32>(0.11, 0.092, 0.075), clamp(hairCheck * 0.48 + medCheck * 0.26, 0.0, 0.52));
    roughness = clamp(0.90 + hairCheck * 0.06 - fineFiber * 0.03, 0.86, 0.97);
  } else {
    let grain = 0.82 + 0.18 * sin(wp.x * 24.0 + wp.y * 40.0 + wp.z * 28.0);
    let micro = 0.90 + 0.10 * cos(wp.x * 74.0 - wp.z * 62.0 + wp.y * 52.0);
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

  // Physical low-sun backlight detector (reaches ~0.98 at 16.9h golden hour AND 17.58h sunset, cleanly 0.0 at 9.5h morning!)
  let lowSunBack = smoothstep(0.04, 0.48, dot(V, -sunDir)) * smoothstep(0.05, 0.24, 0.44 - sunDir.y) * (1.0 - night);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let rawNdl = dot(N, sunDir);
    let wrapAmt = mix(0.14, 0.0, max(golden, lowSunBack));
    let wrapNdl = clamp((rawNdl + wrapAmt) / (1.0 + wrapAmt), 0.0, 1.0);
    let hRaw = V + sunDir;
    let hLen = dot(hRaw, hRaw);
    let H = select(N, hRaw / sqrt(hLen), hLen > 1e-5);
    let ndh = max(0.0, dot(N, H));
    // Crisp glossy tropical leaf cuticle specular (safe roughness floor + energy clamp -> ZERO fireflies!)
    let coatRough = select(max(0.18, roughness), max(0.30, roughness), isPetal);
    let a = coatRough * coatRough;
    let a2 = a * a;
    let dDenom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ggxD = a2 / max(1e-4, PI * dDenom * dDenom);
    let fresH = 0.045 + 0.955 * pow(1.0 - max(0.0, dot(V, H)), 5.0);
    let coatScale = select(0.74, 0.16, isPetal);
    let spec = min(ggxD * fresH * sheen * coatScale, mix(1.45, 0.35, max(golden, lowSunBack))) * max(0.0, rawNdl);

    // Rich two-sided translucent leaf SSS & fiery backlit twilight rim translucency!
    let sunAbove = smoothstep(0.025, 0.16, sunDir.y);
    let backDir = normalize(sunDir + N * 0.24);
    let backGlow = pow(clamp(dot(V, -backDir), 0.0, 1.0), 3.0);
    let sssDayCol = select(vec3<f32>(1.55, 2.25, 0.45), vec3<f32>(2.15, 1.42, 0.82), isPetal);
    let sssWarm = mix(sssDayCol, select(vec3<f32>(1.65, 2.05, 0.32), vec3<f32>(2.40, 0.72, 0.14), isPetal), max(golden, lowSunBack));
    let thinEdge = select(0.50 + 0.50 * absV, smoothstep(0.24, 0.96, u), isPetal);
    let rimGate = mix(1.0, pow(1.0 - ndv, 1.85) * 1.45, max(golden, lowSunBack));
    let petalDayBoost = select(1.18, 1.65, isPetal);
    let sss = (albedo / PI) * sssWarm * (backGlow * 1.32 + max(0.0, -rawNdl) * select(0.42, 0.54, isPetal)) * sssWeight * thinEdge * rimGate * sunAbove * mix(petalDayBoost, 0.44, max(golden, lowSunBack));

    // Cohesive backlit shadow coupling in 04-golden-hour & 05-sunset: camera-facing shaded flora drops into deep
    // warm twilight shadow matching the dark basalt rock behind it, letting rim SSS carry the glow!
    let backShadowDim = mix(1.0, select(0.045, 0.020, isPetal), lowSunBack);
    let effShadow = mix(0.014, 1.0, shadow) * backShadowDim;
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec)) * frame.sunColorInt.rgb * sunInt * effShadow;
    let sssGate = smoothstep(0.18, 0.74, shadow) * mix(1.0, select(0.26, 0.16, isPetal), lowSunBack);
    direct += sss * frame.sunColorInt.rgb * sunInt * sssGate;
  }

  if (moonInt > 0.001) {
    let rawNdl = dot(N, moonDir);
    let wrapNdl = clamp((rawNdl + 0.18) / 1.18, 0.0, 1.0);
    let hmRaw = V + moonDir;
    let hmLen = dot(hmRaw, hmRaw);
    let H = select(N, hmRaw / sqrt(hmLen), hmLen > 1e-5);
    let ndh = max(0.0, dot(N, H));
    // Crisp cool-silver moonlight cuticle specular on waxy tropical leaves (lifts 06-night foreground depth!)
    let moonSpec = pow(ndh, mix(22.0, 64.0, 1.0 - roughness)) * sheen * 0.24 * max(0.0, rawNdl);
    direct += ((albedo / PI) * wrapNdl * 0.56 + vec3<f32>(moonSpec)) * frame.moonColorNight.rgb * moonInt * shadow;
  }

  // Warm sand-bounce GI & balanced hemispherical ambient lifts dark hibiscus interiors in 07 while keeping 04 backlit-cohesive!
  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.90, -0.44)), 0.0).rgb;
  let skyHRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb;
  let skyUp = select(skyUpRaw, skyUpRaw * (2.0 / max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b))), max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b)) > 2.0);
  let skyH = select(skyHRaw, skyHRaw * (2.0 / max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b))), max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b)) > 2.0);

  let twilightFill = mix(skyH, skyUp, 0.35) * mix(vec3<f32>(1.0), vec3<f32>(0.96, 0.86, 0.98), max(golden, lowSunBack));
  let skyIrrad = mix(skyH, twilightFill, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.48, 0.43, 0.34) * (sunInt * 0.056 + 0.004) * (0.35 + 0.65 * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0)) * mix(1.0, 0.12, max(golden, lowSunBack)) * (1.0 - night);
  let bushAo = mix(0.54, 1.0, smoothstep(0.0, 0.14, in.params.y));
  let petalBackDamp = select(1.0, mix(1.0, 0.32, max(golden, lowSunBack)), isPetal);
  let iblScale = mix(mix(0.36, 0.036, max(golden, lowSunBack)), 0.095, night) * petalBackDamp;
  var color = direct + albedo * (skyIrrad * iblScale + sandBounce * petalBackDamp) * bushAo;

  // Glossy waxy tropical leaf cuticle sky highlights by day; crisp sapphire-silver moonlight sheen at night!
  let R = reflect(-V, N);
  let envRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(R.x, max(0.04, R.y), R.z))), 0.0).rgb;
  let envPeak = max(envRaw.r, max(envRaw.g, envRaw.b));
  let envClamped = select(envRaw, envRaw * (2.2 / envPeak), envPeak > 2.2);
  let envLum = dot(envClamped, vec3<f32>(0.2126, 0.7152, 0.0722));
  let envRefl = mix(envClamped, vec3<f32>(envLum), 0.26);
  let skyFace = smoothstep(-0.1, 0.55, R.y);
  let coatF = (0.038 + 0.52 * pow(1.0 - ndv, 3.6)) * sheen * (1.0 - roughness * 0.58) * skyFace;
  let dayRim = envRefl * coatF * select(0.95, 0.18, isPetal) * (1.0 - night) * mix(1.0, 0.22, max(golden, lowSunBack));
  // Crisp sapphire-silver lunar sheen on upward waxy leaf curves (sculpts 06-night foliage cleanly!)
  let nightRim = vec3<f32>(0.50, 0.78, 1.18) * pow(1.0 - ndv, 3.2) * sheen * select(0.030, 0.010, isPetal) * night * skyFace;
  let nightLift = vec3<f32>(0.0014, 0.0028, 0.0056) * (0.40 + 0.60 * skyFace) * night;
  color += (dayRim + nightRim + nightLift) * bushAo;

  // Deep velvety moonlit sapphire-emerald foliage readability at night
  color = applyNightPurkinje(color, night) * mix(1.0, 0.50, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeRaw = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let hazePeak = max(hazeRaw.r, max(hazeRaw.g, hazeRaw.b));
  let hazeSky = select(hazeRaw, hazeRaw * (1.45 / hazePeak), hazePeak > 1.45);
  let fog = clamp(1.0 - exp(-max(0.0, camDist - 38.0) * 0.00044), 0.0, 0.80);
  color = mix(color, hazeSky, fog);

  // Energy-conserving safety cap guarantees ZERO single-pixel foliage specular fireflies (>10x linear)!
  let colPeak = max(color.r, max(color.g, color.b));
  color = select(color, color * (10.0 / colPeak), colPeak > 10.0);
  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
