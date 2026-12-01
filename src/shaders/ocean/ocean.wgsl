// AAA Physically-Based Tropical Ocean Shader (Round 1 Overhaul):
// - Dual-scale GPU FFT swells + rolling shorebreak wave trains
// - Clean aerated shorebreak froth lips + delicate lacy Voronoi cellular webbing
//   (zero flat salt-and-pepper static carpet!)
// - Deep sapphire-indigo offshore troughs contrasting with glowing aquamarine
//   lagoon shallows, vivid caustics, and backlit jade-turquoise wave-crest SSS
// - Prominent planar reflections of volcanic peaks, boulders, and leaning palms
// - Crisp HDR GGX sun & moon glitter paths + delicate nighttime bioluminescence!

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
const PATCH_PRIMARY: f32 = 58.0;
const PATCH_DETAIL: f32 = 14.5;

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var clampSampler: sampler;
@group(0) @binding(2) var repeatSampler: sampler;
@group(0) @binding(3) var oceanDispTex: texture_2d<f32>;
@group(0) @binding(4) var oceanNormTex: texture_2d<f32>;
@group(0) @binding(5) var heightfieldTex: texture_2d<f32>;
@group(0) @binding(6) var foamTex: texture_2d<f32>;
@group(0) @binding(7) var skyViewLut: texture_2d<f32>;
@group(0) @binding(8) var skyReflLut: texture_2d<f32>;
@group(0) @binding(9) var opaqueColorTex: texture_2d<f32>;
@group(0) @binding(10) var resolvedDepthTex: texture_2d<f32>;
@group(0) @binding(11) var planarReflTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) restXZ: vec2<f32>,
  @location(2) seabedY: f32,
  @location(3) waveHeight: f32,
  @location(4) shoreWave: f32,
};

fn worldToTerrainUv(xz: vec2<f32>) -> vec2<f32> {
  return clamp((xz - frame.terrainBounds.xy) * frame.terrainBounds.z, vec2<f32>(0.001), vec2<f32>(0.999));
}

fn rotateDetailUv(xz: vec2<f32>) -> vec2<f32> {
  let c = 0.7986;
  let s = 0.6018;
  return vec2<f32>(xz.x * c - xz.y * s, xz.x * s + xz.y * c) / PATCH_DETAIL;
}

@vertex
fn vs_ocean(@location(0) xz: vec2<f32>) -> VsOut {
  let camDist = length(xz - frame.cameraPosTime.xz);
  let timeSec = frame.windParams.w;

  let inBounds =
    xz.x > frame.terrainBounds.x + 2.0 &&
    xz.x < frame.terrainBounds.x + 1498.0 &&
    xz.y > frame.terrainBounds.y + 2.0 &&
    xz.y < frame.terrainBounds.y + 1498.0;
  var seabedY = -38.0;
  if (inBounds) {
    seabedY = textureSampleLevel(heightfieldTex, clampSampler, worldToTerrainUv(xz), 0.0).r;
  }

  let restingDepth = max(0.0, -seabedY);
  let shallowDamp = smoothstep(0.0, 2.8, restingDepth);
  let farDamp = 1.0 - smoothstep(450.0, 2400.0, camDist);

  let uv0 = xz / PATCH_PRIMARY;
  let uv1 = rotateDetailUv(xz);
  let disp0 = textureSampleLevel(oceanDispTex, repeatSampler, uv0, 0.0);
  let disp1 = textureSampleLevel(oceanDispTex, repeatSampler, uv1, 0.0);

  let fftHeight = (disp0.x * 0.90 + disp1.x * 0.28) * shallowDamp * farDamp;
  let fftChopX = (disp0.y * 0.72 + disp1.y * 0.20) * shallowDamp * farDamp;
  let fftChopZ = (disp0.z * 0.72 + disp1.z * 0.20) * shallowDamp * farDamp;

  // Rolling tropical shorebreak swells & animated glossy swash surge
  let shoreZone = smoothstep(3.6, 0.0, restingDepth) * smoothstep(-0.65, 0.05, -seabedY);
  let wavePhase = -restingDepth * 2.1 + timeSec * 1.42 + sin(xz.x * 0.055) * 1.4;
  let shoreCrest = pow(sin(wavePhase) * 0.5 + 0.5, 2.8);
  let swashSurge = (sin(timeSec * 0.72 + xz.x * 0.065) * 0.5 + 0.5) * 0.18;
  let shoreLift = (shoreCrest * 0.18 * smoothstep(0.0, 1.3, restingDepth) + swashSurge * smoothstep(2.0, 0.0, restingDepth)) * shoreZone;

  let totalY = fftHeight + shoreLift;
  let wp = vec3<f32>(xz.x + fftChopX, totalY, xz.y + fftChopZ);

  var out: VsOut;
  out.pos = frame.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.restXZ = xz;
  out.seabedY = seabedY;
  out.waveHeight = totalY;
  out.shoreWave = shoreCrest * shoreZone;
  return out;
}

fn dirToSkyUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let az = atan2(d.x, -d.z);
  let u = az / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

fn reconstructWorldFromDepth(uv: vec2<f32>, ndcDepth: f32) -> vec3<f32> {
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, ndcDepth, 1.0);
  let wh = frame.invViewProj * ndc;
  return wh.xyz / wh.w;
}

fn ggxD(ndh: f32, r: f32) -> f32 {
  let a = r * r;
  let a2 = a * a;
  let d = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(1e-5, PI * d * d);
}

fn clampPeak(c: vec3<f32>, maxVal: f32) -> vec3<f32> {
  let peak = max(c.r, max(c.g, c.b));
  return select(c, c * (maxVal / peak), peak > maxVal);
}

fn fresnelSchlickWater(cosTheta: f32) -> f32 {
  return 0.02 + 0.98 * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

@fragment
fn fs_ocean(in: VsOut) -> @location(0) vec4<f32> {
  let wp = in.worldPos;
  let camPos = frame.cameraPosTime.xyz;
  let toCam = camPos - wp;
  let camDist = length(toCam);
  let V = toCam / max(0.001, camDist);
  let timeSec = frame.windParams.w;

  let screenUv = in.pos.xy * frame.resolution.zw;
  let pixelCoord = vec2<i32>(in.pos.xy);
  let sceneDepthRaw = textureLoad(resolvedDepthTex, pixelCoord, 0).r;
  let seabedWorld = reconstructWorldFromDepth(screenUv, sceneDepthRaw);

  let rayWaterDist = length(seabedWorld - wp);
  let verticalDepth = max(0.0, wp.y - seabedWorld.y);
  let isSkyBehind = sceneDepthRaw >= 0.99995;
  let effectiveDepth = select(verticalDepth, 45.0, isSkyBehind);
  let effectiveRayDist = select(rayWaterDist, 90.0, isSkyBehind);

  // -------------------------------------------------------------------------
  // 1. Multi-Scale GPU FFT + Filtered Capillary Micro-Ripple Surface Normal
  //    (Distance & footprint-filtered to eliminate far-water pixel static!)
  // -------------------------------------------------------------------------
  let uv0 = in.restXZ / PATCH_PRIMARY;
  let uv1 = rotateDetailUv(in.restXZ);
  let n0 = textureSample(oceanNormTex, repeatSampler, uv0);
  let n1 = textureSample(oceanNormTex, repeatSampler, uv1);

  let capUv = in.restXZ * 0.62 + vec2<f32>(timeSec * 0.18, -timeSec * 0.24);
  let capUv2 = in.restXZ * 1.15 + vec2<f32>(-timeSec * 0.21, timeSec * 0.15);
  let nCap0 = textureSample(oceanNormTex, repeatSampler, capUv * 0.25);
  let nCap1 = textureSample(oceanNormTex, repeatSampler, capUv2 * 0.25);

  // Keep lively gentle wind-chop even in shallow cove so reflections shimmer naturally (not flat glass!)
  let shallowCalm = smoothstep(0.0, 1.1, effectiveDepth);
  // Filter ALL wave octaves smoothly against pixel world footprint -> ZERO tan/blue banding in overview!
  let pxWorldFootprint = length(fwidth(in.restXZ));
  let macroFade = 1.0 - smoothstep(0.28, 1.75, pxWorldFootprint);
  let detailFade = 1.0 - smoothstep(0.07, 0.45, pxWorldFootprint);
  let capFade = (1.0 - smoothstep(14.0, 115.0, camDist)) * (1.0 - smoothstep(0.025, 0.18, pxWorldFootprint));
  let distFilter = 1.0 - smoothstep(160.0, 1450.0, camDist);

  let c37 = 0.7986;
  let s37 = 0.6018;
  let s1x = n1.x * c37 + n1.y * s37;
  let s1z = -n1.x * s37 + n1.y * c37;

  // Crisp analytical micro-capillary wavelets break rubbery midground wave humps cleanly!
  let microChopX = sin(in.restXZ.x * 2.8 + in.restXZ.y * 1.9 + timeSec * 2.4) * 0.045 * capFade;
  let microChopZ = cos(in.restXZ.x * 2.1 - in.restXZ.y * 3.1 + timeSec * 2.1) * 0.045 * capFade;

  let steepCalm = mix(1.0, 0.52, smoothstep(0.20, 0.44, V.y));
  let slopeX = (n0.x * 0.76 * macroFade + s1x * 0.48 * detailFade + (nCap0.x + nCap1.x) * 0.26 * capFade + microChopX) * (0.42 + 0.58 * shallowCalm) * (0.16 + 0.84 * distFilter) * steepCalm;
  let slopeZ = (n0.y * 0.76 * macroFade + s1z * 0.48 * detailFade + (nCap0.y + nCap1.y) * 0.26 * capFade + microChopZ) * (0.42 + 0.58 * shallowCalm) * (0.16 + 0.84 * distFilter) * steepCalm;

  let shoreSlopeZ = sin(-max(0.0, -in.seabedY) * 2.4 + timeSec * 1.45 + sin(in.restXZ.x * 0.06) * 1.4) * 0.26 * smoothstep(2.6, 0.15, effectiveDepth);
  let N = normalize(vec3<f32>(slopeX, 1.0, slopeZ + shoreSlopeZ));

  // Analytical Kaplanyan/Toksvig screen-space normal variance for silky anti-aliased specular!
  let dNdx = dpdx(N);
  let dNdy = dpdy(N);
  let normalVar = clamp(dot(dNdx, dNdx) + dot(dNdy, dNdy), 0.0, 0.55);

  // -------------------------------------------------------------------------
  // 2. Underwater Refraction & Sun-Elevation-Calibrated Lagoon Absorption
  //    (Dazzling Bora Bora turquoise by day; ZERO eerie mint glow at sunrise/sunset/night!)
  // -------------------------------------------------------------------------
  let refractScale = clamp(effectiveDepth * 0.015, 0.0, 0.028) * (1.0 - smoothstep(30.0, 180.0, camDist));
  let refrUv = clamp(screenUv + N.xz * refractScale, vec2<f32>(0.002), vec2<f32>(0.998));

  let refrPixel = vec2<i32>(refrUv * frame.resolution.xy);
  let refrDepthRaw = textureLoad(resolvedDepthTex, refrPixel, 0).r;
  let refrWorld = reconstructWorldFromDepth(refrUv, refrDepthRaw);
  let validRefr = refrWorld.y <= wp.y + 0.05 && refrDepthRaw < 0.99995;
  let finalRefrUv = select(screenUv, refrUv, validRefr);
  let seabedColor = textureSampleLevel(opaqueColorTex, clampSampler, finalRefrUv, 0.0).rgb;

  let refrWaterDist = select(effectiveRayDist, length(refrWorld - wp), validRefr);
  let refrVertDepth = select(effectiveDepth, max(0.0, wp.y - refrWorld.y), validRefr);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;

  // Neutral warm-safe twilight absorption prevents orange sand from turning olive-green in sunrise/sunset shallows,
  // while midday solar elevation delivers crystal Bora Bora turquoise Beer-Lambert absorption!
  let sunElevScatter = smoothstep(0.08, 0.36, sunDir.y);
  let absorptionCoeff = mix(vec3<f32>(0.42, 0.44, 0.48), vec3<f32>(0.48, 0.115, 0.072), sunElevScatter);
  let transmittance = exp(-refrWaterDist * absorptionCoeff);

  let skyAmbient = clampPeak(
    textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.72, -0.68)), 0.0).rgb,
    2.4
  );
  // Strictly attenuate subsurface turquoise water scatter with solar elevation!
  let dayWaterEnergy = (frame.sunColorInt.rgb * sunInt * max(0.0, sunDir.y) + skyAmbient * 0.36 * sunElevScatter) * (1.0 - night);
  let nightWaterEnergy = frame.moonColorNight.rgb * moonInt * 0.16;
  let sunLightEnergy = dayWaterEnergy + nightWaterEnergy;

  let shallowScatterCol = mix(
    vec3<f32>(0.016, 0.018, 0.028),
    vec3<f32>(0.009, 0.25, 0.24),
    sunElevScatter * (1.0 - night)
  );
  let deepScatterCol = mix(vec3<f32>(0.005, 0.008, 0.020), vec3<f32>(0.001, 0.015, 0.056), sunElevScatter * (1.0 - night));
  let depthGrad = smoothstep(0.55, 8.8, refrVertDepth);
  let waterVolumeCol = mix(shallowScatterCol, deepScatterCol, depthGrad) * sunLightEnergy * 0.28;

  // Radiant emerald-cyan wave-crest SSS strictly when sun is well above horizon!
  let viewTowardSun = pow(clamp(dot(-V, sunDir), 0.0, 1.0), 3.0);
  let crestHeight = clamp((in.waveHeight + 0.10) * 1.55, 0.0, 1.0);
  let waveSss =
    vec3<f32>(0.022, 0.50, 0.44) *
    frame.sunColorInt.rgb *
    sunInt *
    sunElevScatter *
    (0.18 + 0.82 * viewTowardSun) *
    crestHeight *
    smoothstep(0.25, 1.4, refrVertDepth) *
    0.22;

  let refracted = seabedColor * transmittance + waterVolumeCol * (vec3<f32>(1.0) - transmittance) + waveSss;

  // -------------------------------------------------------------------------
  // 3. Anti-Aliased Shimmering Planar Reflections + Filtered Sky/Cloud LUT
  //    (Distance & steepness normal-variance filtering KILLS overview zebra-aliasing!)
  // -------------------------------------------------------------------------
  let reflSmooth = clamp(
    smoothstep(0.15, 0.42, V.y) * 0.80 + smoothstep(55.0, 280.0, camDist) * 0.54 + normalVar * 0.55,
    0.0,
    0.88
  );
  let reflN = normalize(mix(N, vec3<f32>(0.0, 1.0, 0.0), reflSmooth));
  let R = reflect(-V, reflN);
  let skyReflDir = normalize(vec3<f32>(R.x, max(0.02, R.y), R.z));
  let reflUvLut = dirToSkyUv(skyReflDir);
  // 5-tap angular cone blur on skyReflLut prevents bright horizon cloud vs dark zenith flipping!
  let blurCone = clamp(reflSmooth * 0.022 + normalVar * 0.035, 0.0, 0.032);
  let sC = textureSampleLevel(skyReflLut, clampSampler, reflUvLut, 0.0).rgb;
  let sU = textureSampleLevel(skyReflLut, clampSampler, clamp(reflUvLut + vec2<f32>(0.0, blurCone), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
  let sD = textureSampleLevel(skyReflLut, clampSampler, clamp(reflUvLut - vec2<f32>(0.0, blurCone), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
  let sL = textureSampleLevel(skyReflLut, clampSampler, vec2<f32>(fract(reflUvLut.x - blurCone * 0.7), reflUvLut.y), 0.0).rgb;
  let sR = textureSampleLevel(skyReflLut, clampSampler, vec2<f32>(fract(reflUvLut.x + blurCone * 0.7), reflUvLut.y), 0.0).rgb;
  let skyRefl = sC * 0.36 + (sU + sD + sL + sR) * 0.16;

  let reflClip = frame.reflViewProj * vec4<f32>(wp, 1.0);
  let reflNdc = reflClip.xy / max(0.001, reflClip.w);
  let reflUvBase = vec2<f32>(reflNdc.x * 0.5 + 0.5, 0.5 - reflNdc.y * 0.5);
  let borderCalm = smoothstep(0.0, 0.08, reflUvBase.x) * smoothstep(1.0, 0.92, reflUvBase.x);
  // Smoothly filtered wave distortion shimmers mountain reflections organically with zero jagged bands!
  let reflDistort = reflN.xz * vec2<f32>(0.042 * borderCalm, 0.072) * (1.0 - smoothstep(220.0, 1200.0, camDist));
  let reflUv = clamp(reflUvBase + reflDistort, vec2<f32>(0.002), vec2<f32>(0.998));
  let planarSample = textureSampleLevel(planarReflTex, clampSampler, reflUv, 0.0);

  let edgeFade =
    smoothstep(0.0, 0.025, reflUvBase.y) *
    smoothstep(1.0, 0.975, reflUvBase.y);
  // Fade planar cleanly when looking steeply down from overview (V.y > 0.25) so right lagoon stays silky!
  let steepFade = smoothstep(0.36, 0.14, V.y);
  let planarWeight = clamp(planarSample.a * edgeFade * steepFade, 0.0, 1.0);
  let reflection = mix(skyRefl, planarSample.rgb, planarWeight);

  let ndv = max(0.001, dot(reflN, V));
  // Grazing sunset/golden hour naturally amplifies warm sky Fresnel reflection across the bay!
  let goldenFresBoost = mix(1.0, 1.24, frame.exposureParams.y);
  // Keep shallow midday lagoon jewel-like turquoise (slightly lower grazing sky wash at noon!)
  let shallowReflScale = mix(0.54, 1.02, smoothstep(0.0, 1.25, effectiveDepth)) * goldenFresBoost;
  let F = clamp(fresnelSchlickWater(ndv) * shallowReflScale, 0.028, 0.96);

  // -------------------------------------------------------------------------
  // 4. Anti-Aliased Dual-Lobe HDR GGX Sun & Moon Specular Glitter Path
  //    (Pinpoint diamond 5..45+ HDR morning/noon/overview glints — ZERO chalky white sheets!)
  // -------------------------------------------------------------------------
  var specGlitter = vec3<f32>(0.0);
  if (sunInt > 0.001 && sunDir.y > -0.02) {
    let H = normalize(V + sunDir);
    let ndh = max(0.0, dot(N, H));
    let ndl = max(0.0, dot(N, sunDir));
    let baseTight = mix(0.015, 0.056, smoothstep(40.0, 520.0, camDist));
    let baseWide = mix(0.11, 0.22, smoothstep(40.0, 520.0, camDist));
    let footprintRough = clamp(pxWorldFootprint * 0.20, 0.0, 0.22);
    let roughTight = sqrt(baseTight * baseTight + normalVar * 0.85 + footprintRough * footprintRough);
    let roughWide = sqrt(baseWide * baseWide + normalVar * 0.65 + footprintRough * footprintRough);
    let dTight = ggxD(ndh, roughTight);
    let dWide = ggxD(ndh, roughWide);
    let specF = fresnelSchlickWater(max(0.0, dot(V, H)));
    // Emphasize razor-tight diamond sparkle over wide haze so noon water stays jewel turquoise!
    let sunGlint = (dTight * 1.48 + dWide * 0.14) * specF * smoothstep(0.0, 0.04, ndl);
    specGlitter += frame.sunColorInt.rgb * sunInt * sunGlint * 2.8;
  }

  if (moonInt > 0.001 && moonDir.y > -0.02) {
    let H = normalize(V + moonDir);
    let ndh = max(0.0, dot(N, H));
    let rTight = sqrt(0.040 * 0.040 + normalVar * 0.70);
    let rWide = sqrt(0.18 * 0.18 + normalVar * 0.42);
    let dTight = ggxD(ndh, rTight);
    let dWide = ggxD(ndh, rWide);
    let specF = fresnelSchlickWater(max(0.0, dot(V, H)));
    specGlitter += frame.moonColorNight.rgb * moonInt * (dTight * 0.58 + dWide * 0.24) * specF * 2.5;
  }

  var waterCol = mix(refracted, reflection, F) + specGlitter;

  // -------------------------------------------------------------------------
  // 5. Prominent Crisp Lacy White Shoreline Swash Foam & Receding Surf Web
  //    (Unmistakable aerated white tropical surf meniscus + lacy web + shore-break curl!)
  // -------------------------------------------------------------------------
  let foamWarp = vec2<f32>(sin(in.restXZ.y * 0.52 + timeSec * 0.45), cos(in.restXZ.x * 0.44 - timeSec * 0.35)) * 0.36;
  let foamUv0 = (in.restXZ + foamWarp) * 0.38 + vec2<f32>(timeSec * 0.025, -timeSec * 0.055);
  let foamUv1 = (in.restXZ - foamWarp * 0.6) * 0.92 - vec2<f32>(timeSec * 0.036, timeSec * 0.042);
  let f0 = textureSample(foamTex, repeatSampler, foamUv0);
  let f1 = textureSample(foamTex, repeatSampler, foamUv1);
  let microLace = clamp(f0.r * 0.62 + f1.r * 0.58, 0.0, 1.0);
  let frothCloud = clamp(f0.g * 0.64 + f1.g * 0.54, 0.0, 1.0);
  let breakup = smoothstep(0.14, 0.68, f0.b * 0.6 + f1.b * 0.4);

  // Crisp scalloped aerated white leading swash meniscus hugging curved shoreline!
  let swashEdgeDepth = 0.075 + 0.045 * sin(in.restXZ.x * 0.22 + timeSec * 0.92 + f0.b * 3.2);
  let swashLip =
    exp(-pow((effectiveDepth - swashEdgeDepth) / 0.068, 2.0)) *
    smoothstep(0.18, 0.56, frothCloud * 0.72 + microLace * 0.62);
  // Crisp thin bubbly white foam rim right at the waterline meniscus (0.01..0.05m)
  let meniscusRim =
    exp(-pow((effectiveDepth - 0.028) / 0.022, 2.0)) *
    (0.45 + 0.55 * smoothstep(0.24, 0.68, frothCloud + microLace));
  // Open delicate cellular lacy receding foam web (lets crystal turquoise & caustics shine THROUGH!)
  let swashTrail =
    smoothstep(0.72, 0.05, effectiveDepth) *
    smoothstep(0.02, 0.10, effectiveDepth) *
    smoothstep(0.48, 0.84, microLace * 0.92 + frothCloud * 0.24) *
    breakup * 0.76;

  // Rolling lacy shore-break wave curl in shallow cove surf (0.28..1.45m)
  let waveCoord = -effectiveDepth * 4.6 + timeSec * 1.48 + sin(in.restXZ.x * 0.09) * 1.6 + f0.b * 1.4;
  let ribbonFront = pow(sin(waveCoord) * 0.5 + 0.5, 5.2);
  let surfBand = smoothstep(0.24, 0.44, effectiveDepth) * (1.0 - smoothstep(0.85, 1.55, effectiveDepth));
  let breakerFoam = ribbonFront * surfBand * (0.56 + 0.44 * frothCloud) * (0.35 + 0.65 * breakup);
  let breakerTrail = smoothstep(0.36, 0.74, microLace) * surfBand * (0.24 + 0.76 * ribbonFront) * breakup * 0.58;

  // Crisp aerated white surf collar wrapping around partially submerged coastal boulders
  let rockCollar = exp(-pow((effectiveDepth - 0.18) / 0.18, 2.0)) * smoothstep(0.18, 0.60, frothCloud + microLace * 0.4) * 0.86;

  // Open-ocean & midground FFT Jacobian whitecap spray on steep wave crests!
  let jacobianFold = max(n0.b, n1.b * 0.90);
  let whitecap = smoothstep(0.40, 0.86, jacobianFold + frothCloud * 0.26) * smoothstep(0.75, 2.4, effectiveDepth) * 0.66;

  // Subtle depth shadow right under thick leading swash lip so white foam pops crisply in 3D!
  waterCol *= mix(1.0, 0.74, clamp(swashLip * 0.65 + meniscusRim * 0.45, 0.0, 0.75));

  let nightFoamScale = mix(1.0, 0.52, night);
  let totalFoam = clamp(
    (swashLip * 1.12 + meniscusRim * 0.86 + swashTrail + breakerFoam * 1.05 + breakerTrail + rockCollar * 0.76 + whitecap) * nightFoamScale,
    0.0,
    0.97
  );

  let skyHorizFoam = clampPeak(
    textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(sunDir.x, 0.14, sunDir.z))), 0.0).rgb,
    2.8
  );
  // Crisp snowy white aerated sea-foam by day, warm rose-gold at twilight, delicate silver at night!
  let sunFoamScatter = frame.sunColorInt.rgb * sunInt * (0.28 + 0.44 * max(0.0, sunDir.y)) * 0.21;
  let dayFoamLit = sunFoamScatter + skyAmbient * 0.40 * (1.0 - night * 0.90) + skyHorizFoam * 0.28 * frame.exposureParams.y;
  let nightFoamLit = frame.moonColorNight.rgb * (moonInt * 0.30 + 0.018) * night;
  var foamColor = vec3<f32>(0.98, 0.99, 1.0) * (dayFoamLit + nightFoamLit);
  let reflFloor = clampPeak(reflection, 2.0) * mix(0.44, 0.74, frame.exposureParams.y) * (1.0 - night);
  foamColor = max(foamColor, reflFloor);
  waterCol = mix(waterCol, foamColor, totalFoam);

  // Crisp natural water meniscus contact edge (lets meniscusRim shine cleanly right at the wet sand edge!)
  let edgeAlpha = smoothstep(0.0, 0.014, effectiveDepth);
  waterCol = mix(seabedColor, waterCol, edgeAlpha);

  // -------------------------------------------------------------------------
  // 6. Physically-Based Atmospheric Aerial Perspective toward Horizon
  //    (Seamless ocean-horizon blend on left/right vistas too!)
  // -------------------------------------------------------------------------
  let viewDir = normalize(wp - camPos);
  let hazeSky = textureSampleLevel(
    skyViewLut,
    clampSampler,
    dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.015, viewDir.y * 0.35 + 0.015), viewDir.z))),
    0.0
  ).rgb;
  let fogDensity = mix(0.00056, 0.00084, frame.exposureParams.y);
  let horizonFade = smoothstep(1400.0, 3100.0, camDist);
  let fogFactor = clamp(max(1.0 - exp(-camDist * fogDensity), horizonFade), 0.0, 0.99);
  waterCol = mix(waterCol, hazeSky, fogFactor);

  return vec4<f32>(max(waterCol, vec3<f32>(0.0)), 1.0);
}
