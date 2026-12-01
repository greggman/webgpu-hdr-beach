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
  let baseN = normalize(select(-in.worldNormal, in.worldNormal, isFront));

  let u = in.uv.x;
  let v = in.uv.y;
  let absV = abs(v);
  let sssWeight = in.colorSss.a;
  let isBotanical = u >= 0.0;
  let isDriftwood = u <= -1.5;
  let isPetal = isBotanical && sssWeight >= 0.70;
  let isFern = isBotanical && sssWeight >= 0.57 && sssWeight < 0.70;
  let isLeaf = isBotanical && !isPetal && !isFern;

  var albedo = in.colorSss.rgb;
  var roughness = in.params.x;
  let sheen = in.params.w;
  var nPerturb = vec3<f32>(0.0);

  // Compute screen-space UV derivatives before any alpha cutout discard (100% WGSL uniform!)
  let dp1 = dpdx(wp);
  let dp2 = dpdy(wp);
  let duv1 = dpdx(in.uv);
  let duv2 = dpdy(in.uv);

  // Procedural botanical alpha silhouette cutout:
  // - Tropical hibiscus leaves: authentic serrated/toothed outer leaf margins!
  // - Coastal sword ferns: 18 pairs of delicate feathery pinnate leaflets along central rachis!
  if (isLeaf && sheen > 0.45) {
    let toothZone = smoothstep(0.20, 0.36, u) * smoothstep(0.96, 0.76, u);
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
    let pinnaEnv = smoothstep(0.04, 0.18, u) * smoothstep(1.0, 0.88, u);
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
    // Organic curving pinnate tropical leaf venation (smooth curved lateral veins, NOT harsh straight V-stripes!)
    let midrib = exp(-absV * 19.0) * smoothstep(1.0, 0.06, u);
    let curvedArc = u * 1.15 - pow(absV, 1.38) * 0.54;
    let veinPhase = curvedArc * 30.0 + sin(u * 6.0) * 0.6;
    let latVein = pow(max(0.0, sin(veinPhase)), 4.0) * smoothstep(0.05, 0.22, absV) * smoothstep(0.96, 0.16, absV);
    let fineNet = sin(u * 85.0) * sin(absV * 48.0) * 0.5 + 0.5;
    // Soft natural quilted lamina pillow relief between curving veins!
    let midSlope = sign(v) * exp(-absV * 14.0) * 0.36;
    let veinSlope = cos(veinPhase) * 0.22 * smoothstep(0.05, 0.24, absV);
    nPerturb = (surfT * veinSlope * 0.65 + surfB * (midSlope + veinSlope * 0.85)) * tbnWeight;

    // Rich botanical chlorophyll modulation: warm sunlit chartreuse veins & lush waxy emerald lamina!
    let macroVar = 0.88 + 0.18 * sin(wp.x * 2.7 - wp.z * 3.1 + wp.y * 4.3);
    let veinCol = albedo * vec3<f32>(1.65, 2.05, 0.82) + vec3<f32>(0.014, 0.036, 0.005);
    albedo = albedo * macroVar * mix(0.86, 1.08, fineNet * 0.30 + (1.0 - absV) * 0.30);
    albedo = mix(albedo, veinCol, clamp(midrib * 0.58 + latVein * 0.40, 0.0, 0.72));
    // Slick glossy waxy hibiscus cuticle (0.16-0.28) catches crisp sky specular highlights!
    roughness = clamp(roughness - (1.0 - latVein) * 0.10 + midrib * 0.08, 0.16, 0.48);
  } else if (isPetal) {
    // Delicate tissue-silk radial hibiscus striations + deep velvety ruby throat eye!
    let fanAng = atan2(v * 0.85, u + 0.22);
    let radRib = sin(fanAng * 28.0 + u * 2.0);
    let silkMicro = sin(fanAng * 76.0 - u * 4.5);
    let ribGrad = (cos(fanAng * 28.0 + u * 2.0) * 0.20 + silkMicro * 0.06) * tbnWeight;
    nPerturb = surfB * ribGrad + surfT * (ribGrad * 0.26);
    // Luminous tissue-silk hibiscus petals (rich translucent scarlet/magenta/apricot glow + velvety crimson throat!)
    let throatVelvet = smoothstep(0.0, 0.34, u);
    let rimLighten = smoothstep(0.48, 1.0, u);
    let throatCol = vec3<f32>(0.18, 0.006, 0.014);
    albedo = mix(throatCol, albedo * 1.42, throatVelvet) * (0.94 + 0.06 * radRib);
    albedo = mix(albedo, min(albedo * 1.38 + vec3<f32>(0.045), vec3<f32>(0.96)), rimLighten * 0.44);
    roughness = clamp(roughness + (1.0 - throatVelvet) * 0.20, 0.26, 0.64);
  } else if (isDriftwood) {
    // Sun-bleached coastal silvery-ivory driftwood (#bfb4a3 ridges, #504940 grain cracks — ZERO dark charcoal wood!)
    let logT = -u - 2.0;
    let warpGrain = sin(logT * 4.2 + v * 3.1) * 0.14 + sin(logT * 9.5 - v * 5.0) * 0.05;
    let crackPhase = (v + warpGrain) * 26.0;
    let deepSplit = smoothstep(0.78, 0.97, abs(sin(crackPhase * 0.5 + sin(logT * 2.8))));
    let fineFiber = sin((v + warpGrain * 0.7) * 95.0 + logT * 6.0) * 0.5 + 0.5;
    let knotCheck = sin(logT * 18.0 + v * 12.0) * 0.5 + 0.5;
    let barkGrad = (cos(crackPhase * 0.5 + sin(logT * 2.8)) * 0.60 + (fineFiber - 0.5) * 0.50) * tbnWeight;
    nPerturb = surfB * barkGrad + surfT * ((knotCheck - 0.5) * 0.22 * tbnWeight);

    let sunBleach = smoothstep(-0.24, 0.62, baseN.y);
    let silverWood = vec3<f32>(0.74, 0.69, 0.61);
    let dampUmber = vec3<f32>(0.32, 0.28, 0.23);
    albedo = mix(dampUmber, silverWood, sunBleach) * mix(0.84, 1.14, fineFiber * 0.65 + knotCheck * 0.35);
    albedo = mix(albedo, vec3<f32>(0.12, 0.10, 0.082), deepSplit * 0.76);
    roughness = clamp(0.90 + deepSplit * 0.08 - fineFiber * 0.04, 0.86, 0.98);
  } else {
    // Organic weathered woody hibiscus bark & tiny coral gravel micro-pitting
    let grain = 0.76 + 0.24 * sin(wp.x * 24.0 + wp.y * 40.0 + wp.z * 28.0);
    let micro = 0.88 + 0.12 * cos(wp.x * 74.0 - wp.z * 62.0 + wp.y * 52.0);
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
  let ndv = max(0.001, dot(N, V));

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let rawNdl = dot(N, sunDir);
    // In backlit golden hour / sunset, remove artificial front-lit wrap so shadow-facing
    // foreground blooms drop naturally into deep twilight silhouette matching the volcanic rocks beside them!
    let wrapAmt = mix(0.14, 0.0, golden);
    let wrapNdl = clamp((rawNdl + wrapAmt) / (1.0 + wrapAmt), 0.0, 1.0);
    let H = normalize(V + sunDir);
    let ndh = max(0.0, dot(N, H));
    // Crisp saturated waxy tropical leaf cuticle specular (gleaming blue-sky & sun glints!)
    let coatRough = select(max(0.16, roughness), max(0.30, roughness), isPetal);
    let a = coatRough * coatRough;
    let a2 = a * a;
    let dDenom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ggxD = a2 / max(1e-5, PI * dDenom * dDenom);
    let fresH = 0.045 + 0.955 * pow(1.0 - max(0.0, dot(V, H)), 5.0);
    let coatScale = select(0.72, 0.14, isPetal);
    let spec = min(ggxD * fresH * sheen * coatScale, 3.8) * max(0.0, rawNdl);

    // Rich sunlit thin-leaf chartreuse-emerald & luminous translucent hibiscus petal subsurface glow!
    // In backlit golden hour, strictly confine SSS to grazing translucent outer edges so shadow cores stay moody!
    let sunAbove = smoothstep(0.015, 0.14, sunDir.y);
    let backDir = normalize(sunDir + N * 0.24);
    let backGlow = pow(clamp(dot(V, -backDir), 0.0, 1.0), 3.0);
    let sssDayCol = select(vec3<f32>(1.45, 2.05, 0.45), vec3<f32>(1.95, 1.38, 0.78), isPetal);
    let sssWarm = mix(sssDayCol, vec3<f32>(1.85, 0.88, 0.18), golden);
    let thinEdge = select(0.46 + 0.54 * absV, smoothstep(0.28, 1.0, u), isPetal);
    let rimGate = mix(1.0, pow(1.0 - ndv, 1.55) * 1.40, golden);
    let petalDayBoost = select(1.0, 1.48, isPetal);
    let sss = (albedo / PI) * sssWarm * (backGlow * 1.05 + max(0.0, -rawNdl) * 0.26) * sssWeight * thinEdge * rimGate * sunAbove * mix(petalDayBoost, 1.0, golden);

    // Strict backlit twilight attenuation on foreground flowers matches dark volcanic boulders beside them in 04!
    let isBacklit = smoothstep(-0.24, 0.46, dot(V, -sunDir));
    let goldenBackDim = mix(1.0, 0.035, golden * isBacklit);
    let effShadow = mix(0.012, 1.0, shadow) * goldenBackDim;
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec)) * frame.sunColorInt.rgb * sunInt * effShadow;
    let sssGate = smoothstep(0.24, 0.78, shadow) * mix(1.0, 0.28, golden * isBacklit);
    direct += sss * frame.sunColorInt.rgb * sunInt * sssGate;
  }

  if (moonInt > 0.001) {
    let rawNdl = dot(N, moonDir);
    let wrapNdl = clamp((rawNdl + 0.16) / 1.16, 0.0, 1.0);
    let H = normalize(V + moonDir);
    let ndh = max(0.0, dot(N, H));
    // Crisp silvery-blue moonlight clearcoat glints on waxy leaves at night (sculpts dark bushes!)
    let moonSpec = pow(ndh, mix(24.0, 72.0, 1.0 - roughness)) * sheen * 0.12 * max(0.0, rawNdl);
    direct += ((albedo / PI) * wrapNdl * 0.48 + vec3<f32>(moonSpec)) * frame.moonColorNight.rgb * moonInt * shadow;
  }

  // TRUE COOL SKY-TINTED SHADOW FILL: backlit golden-hour bushes fall into cool blue-violet shadow
  // contrasting richly against blazing warm golden backlit SSS rims!
  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.90, -0.44)), 0.0).rgb;
  let skyAntiRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(-sunDir.x, 0.35, -sunDir.z))), 0.0).rgb;
  let skyHRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb;
  let skyUp = select(skyUpRaw, skyUpRaw * (2.0 / max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b))), max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b)) > 2.0);
  let skyAnti = select(skyAntiRaw, skyAntiRaw * (2.0 / max(skyAntiRaw.r, max(skyAntiRaw.g, skyAntiRaw.b))), max(skyAntiRaw.r, max(skyAntiRaw.g, skyAntiRaw.b)) > 2.0);
  let skyH = select(skyHRaw, skyHRaw * (2.0 / max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b))), max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b)) > 2.0);

  let coolShadowFill = mix(skyUp, skyAnti, 0.45) * mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.78, 1.32), golden);
  let skyIrrad = mix(mix(skyH, coolShadowFill, golden * 0.78), coolShadowFill, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.22, 0.19, 0.15) * (sunInt * 0.020 + 0.002) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0) * mix(1.0, 0.45, golden);
  // Strong basal contact AO darkening where stems/leaves/driftwood nestle into coral sand
  let bushAo = mix(0.32, 1.0, smoothstep(0.0, 0.14, in.params.y));
  let iblScale = mix(mix(0.26, 0.028, golden), 0.14, night);
  var color = direct + albedo * (skyIrrad * iblScale + sandBounce) * bushAo;

  // Crisp dielectric waxy tropical cuticle sky specular (clean bright highlights WITHOUT turning green leaves navy-blue!)
  let R = reflect(-V, N);
  let envRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(R.x, max(0.04, R.y), R.z))), 0.0).rgb;
  let envPeak = max(envRaw.r, max(envRaw.g, envRaw.b));
  let envClamped = select(envRaw, envRaw * (2.2 / envPeak), envPeak > 2.2);
  let envLum = dot(envClamped, vec3<f32>(0.2126, 0.7152, 0.0722));
  let envRefl = mix(envClamped, vec3<f32>(envLum), 0.36);
  let skyFace = smoothstep(-0.1, 0.55, R.y);
  let coatF = (0.022 + 0.34 * pow(1.0 - ndv, 4.4)) * sheen * (1.0 - roughness * 0.54) * skyFace;
  let dayRim = envRefl * coatF * select(0.46, 0.14, isPetal) * (1.0 - night) * mix(1.0, 0.35, golden);
  // Crisp silver-blue moonlight grazing sheen + subtle ambient floor at night (prevents crushed minLum=0.0 black!)
  let nightRim = frame.moonColorNight.rgb * pow(1.0 - ndv, 3.6) * sheen * select(0.026, 0.012, isPetal) * night * skyFace;
  let nightLift = vec3<f32>(0.0020, 0.0034, 0.0056) * (0.40 + 0.60 * skyFace) * night;
  color += (dayRim + nightRim + nightLift) * bushAo;

  // Velvety midnight silhouettes with crisp delicate moonlit edge glints at night (ZERO chalky grey!)
  color = applyNightPurkinje(color, night) * mix(1.0, 0.44, night);

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00058), 0.0, 0.82);
  color = mix(color, hazeSky, fog);

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
