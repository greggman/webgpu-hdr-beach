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

  let capUv = in.restXZ * 0.55 + vec2<f32>(timeSec * 0.16, -timeSec * 0.22);
  let capUv2 = in.restXZ * 0.92 + vec2<f32>(-timeSec * 0.19, timeSec * 0.13);
  let nCap0 = textureSample(oceanNormTex, repeatSampler, capUv * 0.25);
  let nCap1 = textureSample(oceanNormTex, repeatSampler, capUv2 * 0.25);

  let shallowCalm = smoothstep(0.0, 1.35, effectiveDepth);
  // Filter wave-detail octaves cleanly against pixel footprint so overview water never stipples,
  // while preserving crisp diamond-glinting capillary wavelets across morning & noon shallows!
  let pxWorldFootprint = length(fwidth(in.restXZ));
  let detailFade = 1.0 - smoothstep(0.08, 0.55, pxWorldFootprint);
  let capFade = (1.0 - smoothstep(14.0, 110.0, camDist)) * (1.0 - smoothstep(0.03, 0.22, pxWorldFootprint));
  let distFilter = 1.0 - smoothstep(160.0, 1500.0, camDist);

  let c37 = 0.7986;
  let s37 = 0.6018;
  let s1x = n1.x * c37 + n1.y * s37;
  let s1z = -n1.x * s37 + n1.y * c37;

  let slopeX = (n0.x * 0.74 + s1x * 0.44 * detailFade + (nCap0.x + nCap1.x) * 0.22 * capFade) * (0.26 + 0.74 * shallowCalm) * (0.18 + 0.82 * distFilter);
  let slopeZ = (n0.y * 0.74 + s1z * 0.44 * detailFade + (nCap0.y + nCap1.y) * 0.22 * capFade) * (0.26 + 0.74 * shallowCalm) * (0.18 + 0.82 * distFilter);

  let shoreSlopeZ = sin(-max(0.0, -in.seabedY) * 2.1 + timeSec * 1.42 + sin(in.restXZ.x * 0.055) * 1.4) * 0.24 * smoothstep(2.8, 0.20, effectiveDepth);
  let N = normalize(vec3<f32>(slopeX, 1.0, slopeZ + shoreSlopeZ));

  // Analytical Kaplanyan/Toksvig screen-space normal variance for silky anti-aliased specular!
  let dNdx = dpdx(N);
  let dNdy = dpdy(N);
  let normalVar = clamp(dot(dNdx, dNdx) + dot(dNdy, dNdy), 0.0, 0.55);

  // -------------------------------------------------------------------------
  // 2. Underwater Refraction & Deep Sapphire -> Crystal Turquoise Absorption
  // -------------------------------------------------------------------------
  let refractScale = clamp(effectiveDepth * 0.014, 0.0, 0.028) * (1.0 - smoothstep(30.0, 180.0, camDist));
  let refrUv = clamp(screenUv + N.xz * refractScale, vec2<f32>(0.002), vec2<f32>(0.998));

  let refrPixel = vec2<i32>(refrUv * frame.resolution.xy);
  let refrDepthRaw = textureLoad(resolvedDepthTex, refrPixel, 0).r;
  let refrWorld = reconstructWorldFromDepth(refrUv, refrDepthRaw);
  let validRefr = refrWorld.y <= wp.y + 0.05 && refrDepthRaw < 0.99995;
  let finalRefrUv = select(screenUv, refrUv, validRefr);
  let seabedColor = textureSampleLevel(opaqueColorTex, clampSampler, finalRefrUv, 0.0).rgb;

  let refrWaterDist = select(effectiveRayDist, length(refrWorld - wp), validRefr);
  let refrVertDepth = select(effectiveDepth, max(0.0, wp.y - refrWorld.y), validRefr);

  // Tropical crystal lagoon absorption: bright aqua shallows -> rich emerald -> deep sapphire offshore
  let absorptionCoeff = vec3<f32>(0.48, 0.11, 0.068);
  let transmittance = exp(-refrWaterDist * absorptionCoeff);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;

  let skyAmbient = min(
    textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.72, -0.68)), 0.0).rgb,
    vec3<f32>(2.6)
  );
  // Attenuate shallow cyan scatter naturally at night so moonlit water stays deep velvety indigo!
  let dayWaterEnergy = frame.sunColorInt.rgb * sunInt * max(0.05, sunDir.y) + skyAmbient * 0.42 * (1.0 - night * 0.78);
  let nightWaterEnergy = frame.moonColorNight.rgb * moonInt * 0.24;
  let sunLightEnergy = dayWaterEnergy + nightWaterEnergy;

  let shallowScatterCol = mix(vec3<f32>(0.008, 0.24, 0.23), vec3<f32>(0.003, 0.025, 0.062), night);
  let deepScatterCol = vec3<f32>(0.001, 0.012, 0.048);
  let depthGrad = smoothstep(0.55, 9.0, refrVertDepth);
  let waterVolumeCol = mix(shallowScatterCol, deepScatterCol, depthGrad) * sunLightEnergy * 0.28;

  // Radiant backlit emerald-cyan wave-crest subsurface scattering!
  let viewTowardSun = pow(clamp(dot(-V, sunDir), 0.0, 1.0), 3.0);
  let crestHeight = clamp((in.waveHeight + 0.10) * 1.55, 0.0, 1.0);
  let waveSss =
    vec3<f32>(0.022, 0.50, 0.44) *
    frame.sunColorInt.rgb *
    sunInt *
    (0.18 + 0.82 * viewTowardSun) *
    crestHeight *
    smoothstep(0.15, 1.4, refrVertDepth) *
    0.22;

  let refracted = seabedColor * transmittance + waterVolumeCol * (vec3<f32>(1.0) - transmittance) + waveSss;

  // -------------------------------------------------------------------------
  // 3. Prominent Planar Reflections (Mountains/Boulders/Palms) + Sky/Cloud LUT
  // -------------------------------------------------------------------------
  let R = reflect(-V, N);
  let skyReflDir = normalize(vec3<f32>(R.x, max(0.015, R.y), R.z));
  let skyRefl = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(skyReflDir), 0.0).rgb;

  let reflClip = frame.reflViewProj * vec4<f32>(wp, 1.0);
  let reflNdc = reflClip.xy / max(0.001, reflClip.w);
  let reflUvBase = vec2<f32>(reflNdc.x * 0.5 + 0.5, 0.5 - reflNdc.y * 0.5);
  // Smoothly dampen horizontal UV distortion right at viewport borders to avoid edge seams!
  let borderCalm = smoothstep(0.0, 0.08, reflUvBase.x) * smoothstep(1.0, 0.92, reflUvBase.x);
  let reflDistort = N.xz * vec2<f32>(0.038 * borderCalm, 0.072) * (1.0 - smoothstep(260.0, 1500.0, camDist));
  let reflUv = clamp(reflUvBase + reflDistort, vec2<f32>(0.002), vec2<f32>(0.998));
  let planarSample = textureSampleLevel(planarReflTex, clampSampler, reflUv, 0.0);

  // Clamp horizontal UV cleanly without fading out near viewport X borders (eliminates right-edge stripe!)
  let edgeFade =
    smoothstep(0.0, 0.025, reflUvBase.y) *
    smoothstep(1.0, 0.975, reflUvBase.y);
  let planarWeight = clamp(planarSample.a * edgeFade, 0.0, 1.0);
  let reflection = mix(skyRefl, planarSample.rgb, planarWeight);

  let ndv = max(0.001, dot(N, V));
  // Shallow lagoon lets crystal-clear refracted turquoise seabed glow while mid-bay mirrors volcanic peaks!
  let shallowReflScale = mix(0.64, 1.04, smoothstep(0.0, 1.25, effectiveDepth));
  let F = clamp(fresnelSchlickWater(ndv) * shallowReflScale, 0.03, 0.95);

  // -------------------------------------------------------------------------
  // 4. Anti-Aliased Dual-Lobe HDR GGX Sun & Moon Specular Glitter Path
  //    (Diamond-bright 3..45+ HDR midday & morning sun sparkles + silky overview!)
  // -------------------------------------------------------------------------
  var specGlitter = vec3<f32>(0.0);
  if (sunInt > 0.001 && sunDir.y > -0.02) {
    let H = normalize(V + sunDir);
    let ndh = max(0.0, dot(N, H));
    let ndl = max(0.0, dot(N, sunDir));
    let baseTight = mix(0.021, 0.086, smoothstep(40.0, 620.0, camDist));
    let baseWide = mix(0.14, 0.28, smoothstep(40.0, 620.0, camDist));
    let footprintRough = clamp(pxWorldFootprint * 0.20, 0.0, 0.22);
    let roughTight = sqrt(baseTight * baseTight + normalVar * 1.22 + footprintRough * footprintRough);
    let roughWide = sqrt(baseWide * baseWide + normalVar * 0.85 + footprintRough * footprintRough);
    let dTight = ggxD(ndh, roughTight);
    let dWide = ggxD(ndh, roughWide);
    let specF = fresnelSchlickWater(max(0.0, dot(V, H)));
    // High-energy diamond specular facets unlock genuine >2.0..40+ HDR ocean glints at morning & noon!
    let sunGlint = (dTight * 0.95 + dWide * 0.24) * specF * smoothstep(0.0, 0.04, ndl);
    specGlitter += frame.sunColorInt.rgb * sunInt * sunGlint * 2.25;
  }

  if (moonInt > 0.001 && moonDir.y > -0.02) {
    let H = normalize(V + moonDir);
    let ndh = max(0.0, dot(N, H));
    let rTight = sqrt(0.044 * 0.044 + normalVar * 0.75);
    let rWide = sqrt(0.19 * 0.19 + normalVar * 0.45);
    let dTight = ggxD(ndh, rTight);
    let dWide = ggxD(ndh, rWide);
    let specF = fresnelSchlickWater(max(0.0, dot(V, H)));
    specGlitter += frame.moonColorNight.rgb * moonInt * (dTight * 0.55 + dWide * 0.24) * specF * 2.5;
  }

  var waterCol = mix(refracted, reflection, F) + specGlitter;

  // -------------------------------------------------------------------------
  // 5. Crisp Multi-Stage Aerated Shoreline Swash Foam & Fine Micro-Bubble Lace
  //    (Replaces giant tiled shallow-bay Voronoi cobweb with realistic surf!)
  // -------------------------------------------------------------------------
  let foamWarp = vec2<f32>(sin(in.restXZ.y * 0.45 + timeSec * 0.4), cos(in.restXZ.x * 0.38 - timeSec * 0.35)) * 0.35;
  let foamUv0 = (in.restXZ + foamWarp) * 0.34 + vec2<f32>(timeSec * 0.022, -timeSec * 0.048);
  let foamUv1 = (in.restXZ - foamWarp * 0.6) * 0.78 - vec2<f32>(timeSec * 0.032, timeSec * 0.036);
  let f0 = textureSample(foamTex, repeatSampler, foamUv0);
  let f1 = textureSample(foamTex, repeatSampler, foamUv1);
  let microLace = clamp(f0.r * 0.58 + f1.r * 0.52, 0.0, 1.0);
  let frothCloud = clamp(f0.g * 0.62 + f1.g * 0.48, 0.0, 1.0);
  let breakup = smoothstep(0.24, 0.78, f0.b * 0.6 + f1.b * 0.4);

  // Crisp aerated lacy leading swash edge (ragged frothy micro-bubble edge, zero blurry solid line!)
  let swashEdgeDepth = 0.048 + 0.038 * sin(in.restXZ.x * 0.26 + timeSec * 0.9 + f0.b * 3.2);
  let swashLip =
    exp(-pow((effectiveDepth - swashEdgeDepth) / 0.055, 2.0)) *
    smoothstep(0.18, 0.72, frothCloud * 0.65 + microLace * 0.55);
  let swashTrail = smoothstep(0.28, 0.03, effectiveDepth) * smoothstep(0.015, 0.06, effectiveDepth) * smoothstep(0.38, 0.80, microLace) * breakup * 0.58;

  // Narrow rolling shorebreak wave front confined strictly to the surf zone (< 1.15m depth — NO bay cobweb!)
  let waveCoord = -effectiveDepth * 5.2 + timeSec * 1.48 + sin(in.restXZ.x * 0.09) * 1.6 + f0.b * 1.4;
  let ribbonFront = pow(sin(waveCoord) * 0.5 + 0.5, 8.0);
  let surfBand = smoothstep(0.16, 0.34, effectiveDepth) * (1.0 - smoothstep(0.65, 1.18, effectiveDepth));
  let breakerFoam = ribbonFront * surfBand * (0.42 + 0.58 * frothCloud) * breakup;
  let breakerTrail = smoothstep(0.50, 0.84, microLace) * surfBand * (0.18 + 0.82 * ribbonFront) * breakup * 0.42;

  // Crisp white aerated surf collar around partially submerged coastal boulders
  let rockCollar = exp(-pow((effectiveDepth - 0.14) / 0.14, 2.0)) * smoothstep(0.30, 0.75, frothCloud) * 0.68;

  // Open-ocean FFT Jacobian whitecap crests
  let jacobianFold = max(n0.b, n1.b * 0.85);
  let whitecap = smoothstep(0.54, 0.96, jacobianFold + frothCloud * 0.20) * smoothstep(1.0, 3.2, effectiveDepth) * 0.46;

  // At night, keep foam delicate and subtle right at the breaking swash edge (never opaque milky web!)
  let nightFoamScale = mix(1.0, 0.46, night);
  let totalFoam = clamp(
    (swashLip * 0.94 + swashTrail + breakerFoam * 0.88 + breakerTrail + rockCollar * 0.58 + whitecap) * nightFoamScale,
    0.0,
    0.94
  );

  let skyHorizFoam = min(
    textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(sunDir.x, 0.14, sunDir.z))), 0.0).rgb,
    vec3<f32>(3.0)
  );
  let sunFoamScatter = frame.sunColorInt.rgb * sunInt * (0.22 + 0.34 * max(0.0, sunDir.y)) * 0.14;
  let dayFoamLit = sunFoamScatter + skyAmbient * 0.26 * (1.0 - night * 0.88) + skyHorizFoam * 0.24 * frame.exposureParams.y;
  let nightFoamLit = frame.moonColorNight.rgb * (moonInt * 0.28 + 0.018) * night;
  var foamColor = vec3<f32>(0.96, 0.97, 0.99) * (dayFoamLit + nightFoamLit);
  let reflFloor = min(reflection, vec3<f32>(2.2)) * mix(0.42, 0.72, frame.exposureParams.y) * (1.0 - night);
  foamColor = max(foamColor, reflFloor);
  waterCol = mix(waterCol, foamColor, totalFoam);

  // Smooth crystal-clear feathering right at the 0..3.5cm wet sand contact edge
  let edgeAlpha = smoothstep(0.0, 0.035, effectiveDepth);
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
