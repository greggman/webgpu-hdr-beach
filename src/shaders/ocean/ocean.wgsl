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
@group(0) @binding(12) var shadowSampler: sampler_comparison;
@group(0) @binding(13) var shadowMapArray: texture_depth_2d_array;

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
  let shallowDamp = smoothstep(0.0, 3.2, restingDepth);
  // Damp far-bay swells gracefully starting at 110m (kills isolated pyramid wave tents in 06-night & tall far swells!)
  let farDamp = 1.0 - smoothstep(110.0, 480.0, camDist);

  let uv0 = xz / PATCH_PRIMARY;
  let uv1 = rotateDetailUv(xz);
  let disp0 = textureSampleLevel(oceanDispTex, repeatSampler, uv0, 0.0);
  let disp1 = textureSampleLevel(oceanDispTex, repeatSampler, uv1, 0.0);

  // Graceful sheltered-lagoon rolling swells (natural steepness, ZERO solitary sharp triangular wave peaks!)
  let fftHeight = (disp0.x * 0.56 + disp1.x * 0.16) * shallowDamp * farDamp;
  let fftChopX = (disp0.y * 0.42 + disp1.y * 0.12) * shallowDamp * farDamp;
  let fftChopZ = (disp0.z * 0.42 + disp1.z * 0.12) * shallowDamp * farDamp;

  // Rolling tropical shorebreak swells & animated glossy swash surge STRICTLY on near beach cove
  // (100% ELIMINATES fake elevated turquoise wave bulge halos around distant bay islets in 08-overview!)
  let nearCoveShore = 1.0 - smoothstep(65.0, 130.0, camDist);
  let shoreZone = (1.0 - smoothstep(0.0, 3.6, restingDepth)) * smoothstep(-0.65, 0.05, -seabedY) * nearCoveShore;
  let wavePhase = -restingDepth * 2.1 + timeSec * 1.42 + sin(xz.x * 0.055) * 1.4;
  let shoreCrest = pow(sin(wavePhase) * 0.5 + 0.5, 2.8);
  let swashSurge = (sin(timeSec * 0.72 + xz.x * 0.065) * 0.5 + 0.5) * 0.18;
  let shoreLift = (shoreCrest * 0.18 * smoothstep(0.0, 1.3, restingDepth) + swashSurge * (1.0 - smoothstep(0.0, 2.0, restingDepth))) * shoreZone;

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

// Real-time 2-cascade CSM shadow lookup on water surface so shadowed cove water directly behind
// dark silhouetted headland boulders NEVER ignites an impossible direct sun specular streak (01/05)!
fn sampleOceanShadow(wp: vec3<f32>) -> f32 {
  let isHigh = frame.clipHdrSplit.w > 0.5;
  let shadowTexel = max(frame.terrainBounds.w, 1.0 / 4096.0);
  let resScale = mix(1.0, shadowTexel * 4096.0, 0.45);

  let clip0 = frame.shadowViewProj0 * vec4<f32>(wp + vec3<f32>(0.0, 0.08 * resScale, 0.0), 1.0);
  let ndc0 = clip0.xyz / clip0.w;
  let uv0 = vec2<f32>(ndc0.x * 0.5 + 0.5, 0.5 - ndc0.y * 0.5);
  if (uv0.x > 0.02 && uv0.x < 0.98 && uv0.y > 0.02 && uv0.y < 0.98 && ndc0.z > 0.0 && ndc0.z < 1.0) {
    let bias0 = 0.0008 * resScale;
    if (!isHigh) {
      return textureSampleCompareLevel(shadowMapArray, shadowSampler, uv0, 0, ndc0.z - bias0);
    }
    let t0 = 1.6 * shadowTexel;
    return (
      textureSampleCompareLevel(shadowMapArray, shadowSampler, uv0, 0, ndc0.z - bias0) +
      textureSampleCompareLevel(shadowMapArray, shadowSampler, clamp(uv0 + vec2<f32>(t0, t0), vec2<f32>(0.002), vec2<f32>(0.998)), 0, ndc0.z - bias0) +
      textureSampleCompareLevel(shadowMapArray, shadowSampler, clamp(uv0 - vec2<f32>(t0, t0), vec2<f32>(0.002), vec2<f32>(0.998)), 0, ndc0.z - bias0)
    ) / 3.0;
  }

  let clip1 = frame.shadowViewProj1 * vec4<f32>(wp + vec3<f32>(0.0, 0.25 * resScale, 0.0), 1.0);
  let ndc1 = clip1.xyz / clip1.w;
  let uv1 = vec2<f32>(ndc1.x * 0.5 + 0.5, 0.5 - ndc1.y * 0.5);
  if (uv1.x > 0.02 && uv1.x < 0.98 && uv1.y > 0.02 && uv1.y < 0.98 && ndc1.z > 0.0 && ndc1.z < 1.0) {
    return textureSampleCompareLevel(shadowMapArray, shadowSampler, uv1, 1, ndc1.z - 0.0018 * resScale);
  }
  return 1.0;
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
  let isHigh = frame.clipHdrSplit.w > 0.5;
  let uv0 = in.restXZ / PATCH_PRIMARY;
  let uv1 = rotateDetailUv(in.restXZ);
  let n0 = textureSample(oceanNormTex, repeatSampler, uv0);
  let n1 = textureSample(oceanNormTex, repeatSampler, uv1);

  var nCap0 = n1;
  var nCap1 = n1;
  if (isHigh) {
    let capUv = in.restXZ * 0.62 + vec2<f32>(timeSec * 0.18, -timeSec * 0.24);
    let capUv2 = in.restXZ * 1.15 + vec2<f32>(-timeSec * 0.21, timeSec * 0.15);
    nCap0 = textureSample(oceanNormTex, repeatSampler, capUv * 0.25);
    nCap1 = textureSample(oceanNormTex, repeatSampler, capUv2 * 0.25);
  }

  // Keep lively gentle wind-chop even in shallow cove so reflections shimmer naturally (not flat glass!)
  let shallowCalm = smoothstep(0.0, 1.1, effectiveDepth);
  // Filter ALL wave octaves smoothly against pixel world footprint -> ZERO tan/blue banding in overview!
  let pxWorldFootprint = length(fwidth(in.restXZ));
  let macroFade = 1.0 - smoothstep(0.28, 1.75, pxWorldFootprint);
  let detailFade = 1.0 - smoothstep(0.07, 0.45, pxWorldFootprint);
  // Keep lively capillary wave striations across distant/grazing mountain reflections (01-sunrise mid-left & 05-sunset!)
  let capFade = (1.0 - smoothstep(18.0, 145.0, camDist)) * (1.0 - smoothstep(0.028, 0.22, pxWorldFootprint));
  let distFilter = 1.0 - smoothstep(190.0, 1550.0, camDist);

  let c37 = 0.7986;
  let s37 = 0.6018;
  let s1x = n1.x * c37 + n1.y * s37;
  let s1z = -n1.x * s37 + n1.y * c37;

  // Multi-directional high-frequency capillary ripple wavelets (breaks parallel wave bars & shatters specular into crisp diamonds!)
  let nightCoveSmooth = mix(1.0, 0.24, frame.moonColorNight.w * (1.0 - smoothstep(0.2, 3.0, effectiveDepth)));
  let nightChopCalm = mix(1.0, 0.55, frame.moonColorNight.w) * nightCoveSmooth;
  let microChopX =
    (sin(in.restXZ.x * 3.1 + in.restXZ.y * 2.2 + timeSec * 2.4) * 0.048 +
     sin(in.restXZ.x * 6.4 - in.restXZ.y * 4.8 - timeSec * 3.1) * 0.036 +
     cos(in.restXZ.x * 1.7 - in.restXZ.y * 4.5 + timeSec * 1.9) * 0.034) * capFade * nightChopCalm;
  let microChopZ =
    (cos(in.restXZ.x * 2.3 - in.restXZ.y * 3.5 + timeSec * 2.1) * 0.048 +
     cos(in.restXZ.x * 5.2 + in.restXZ.y * 6.8 - timeSec * 2.9) * 0.036 +
     sin(in.restXZ.x * 4.2 + in.restXZ.y * 1.9 + timeSec * 2.2) * 0.034) * capFade * nightChopCalm;

  let steepCalm = mix(1.0, 0.72, smoothstep(0.22, 0.48, V.y));
  // Patchy trade-wind gust variation + cross-angled mid-bay capillary wavelet breaks up horizontal wave bands in 01, 03 & 08!
  let windGust = 0.72 + 0.48 * (sin(in.restXZ.x * 0.042 + cos(in.restXZ.y * 0.036) * 2.1) * 0.5 + 0.5);
  let crossWave = sin(in.restXZ.x * 0.68 - in.restXZ.y * 0.54 + timeSec * 1.65) * 0.032 * detailFade;
  let crossWaveZ = cos(in.restXZ.x * 0.52 + in.restXZ.y * 0.76 - timeSec * 1.45) * 0.032 * detailFade;
  let slopeX = (n0.x * 0.78 * macroFade + s1x * 0.58 * detailFade * nightCoveSmooth + (nCap0.x + nCap1.x) * 0.34 * capFade * nightChopCalm + microChopX + crossWave) * (0.44 + 0.56 * shallowCalm) * (0.22 + 0.78 * distFilter) * steepCalm * windGust;
  let slopeZ = (n0.y * 0.78 * macroFade + s1z * 0.58 * detailFade * nightCoveSmooth + (nCap0.y + nCap1.y) * 0.34 * capFade * nightChopCalm + microChopZ + crossWaveZ) * (0.44 + 0.56 * shallowCalm) * (0.22 + 0.78 * distFilter) * steepCalm * windGust;

  // Organic curved cross-swell shore ripples (breaks rigid parallel dark purple wave bar in 01-sunrise!)
  let nearBeachShore = 1.0 - smoothstep(55.0, 145.0, camDist);
  let crossPhase = sin(in.restXZ.x * 0.052 + 0.8) * 1.8 + cos(in.restXZ.x * 0.12 - in.restXZ.y * 0.06) * 1.1;
  let shoreSlopeZ = sin(-max(0.0, -in.seabedY) * 2.1 + timeSec * 1.45 + crossPhase) * 0.095 * (1.0 - smoothstep(0.15, 2.4, effectiveDepth)) * nearBeachShore;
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
  // while midday solar elevation delivers rich Bora Bora turquoise-to-cobalt-sapphire Beer-Lambert depth optics!
  let sunElevScatter = smoothstep(0.08, 0.36, sunDir.y);
  let absorptionCoeff = mix(vec3<f32>(0.42, 0.44, 0.48), vec3<f32>(0.54, 0.125, 0.068), sunElevScatter);
  let transmittance = exp(-refrWaterDist * absorptionCoeff);

  let skyAmbient = clampPeak(
    textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.72, -0.68)), 0.0).rgb,
    2.4
  );
  // Strictly attenuate subsurface turquoise water scatter with solar elevation!
  let dayWaterEnergy = (frame.sunColorInt.rgb * sunInt * max(0.0, sunDir.y) + skyAmbient * 0.36 * sunElevScatter) * (1.0 - night);
  let nightWaterEnergy = frame.moonColorNight.rgb * moonInt * 0.16;
  let sunLightEnergy = dayWaterEnergy + nightWaterEnergy;

  // Organic coral-sandbar depth variation breaks up any horizontal shallow-to-deep banding across the mid-lagoon!
  let sandbarVar = (sin(in.restXZ.x * 0.058 + cos(in.restXZ.y * 0.044) * 1.6) * 0.5 + cos(in.restXZ.x * 0.031 - in.restXZ.y * 0.062) * 0.5) * 0.72;
  let organicDepth = max(0.0, refrVertDepth + sandbarVar * smoothstep(0.6, 2.8, refrVertDepth));
  let shallowScatterCol = mix(
    vec3<f32>(0.016, 0.018, 0.028),
    vec3<f32>(0.010, 0.37, 0.35),
    sunElevScatter * (1.0 - night)
  );
  let deepScatterCol = mix(vec3<f32>(0.005, 0.008, 0.020), vec3<f32>(0.004, 0.065, 0.22), sunElevScatter * (1.0 - night));
  let depthGrad = smoothstep(0.42, 6.8, organicDepth);
  // Gently calm hyper-bright turquoise shoal halo around steep distant islets (>140m) in 08-overview!
  let farIsletCalm = smoothstep(135.0, 235.0, camDist) * (1.0 - smoothstep(0.0, 4.5, refrVertDepth));
  let waterVolumeCol = mix(shallowScatterCol, deepScatterCol, clamp(depthGrad + farIsletCalm * 0.42, 0.0, 1.0)) * sunLightEnergy * 0.34;

  // Radiant emerald-turquoise translucent swell-crest SSS (damped cleanly on steep far shoals -> ZERO cyan halos in 08-overview!)
  let viewTowardSun = pow(clamp(dot(-V, sunDir), 0.0, 1.0), 2.6);
  let crestHeight = clamp((in.waveHeight + 0.08) * 1.85, 0.0, 1.0);
  let waveSss =
    vec3<f32>(0.018, 0.56, 0.48) *
    frame.sunColorInt.rgb *
    sunInt *
    sunElevScatter *
    (0.24 + 0.76 * viewTowardSun) *
    crestHeight *
    smoothstep(0.45, 1.8, refrVertDepth) *
    (1.0 - farIsletCalm * 0.85) *
    0.25;

  let refracted = seabedColor * transmittance + waterVolumeCol * (vec3<f32>(1.0) - transmittance) + waveSss;

  // -------------------------------------------------------------------------
  // 3. Anti-Aliased Shimmering Mountain/Cloud Planar Reflections + Clean Azure Sky LUT
  //    (Crisp mountain reflections in 02/03 & ZERO dirty lavender-grey streaks in 03/08!)
  // -------------------------------------------------------------------------
  let overviewElev = smoothstep(0.14, 0.34, V.y);
  let reflSmooth = clamp(
    overviewElev * 0.72 + smoothstep(60.0, 260.0, camDist) * 0.48 + normalVar * 0.55,
    0.0,
    0.84
  );
  let reflN = normalize(mix(N, vec3<f32>(0.0, 1.0, 0.0), reflSmooth));
  let R = reflect(-V, reflN);
  let skyReflDir = normalize(vec3<f32>(R.x, max(0.03, R.y), R.z));
  let reflUvLut = dirToSkyUv(skyReflDir);
  let sC = textureSampleLevel(skyReflLut, clampSampler, reflUvLut, 0.0).rgb;
  var skyReflRaw = sC;
  if (isHigh) {
    let blurCone = clamp(reflSmooth * 0.032 + overviewElev * 0.042 + normalVar * 0.036, 0.0, 0.068);
    let sU = textureSampleLevel(skyReflLut, clampSampler, clamp(reflUvLut + vec2<f32>(0.0, blurCone), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
    let sD = textureSampleLevel(skyReflLut, clampSampler, clamp(reflUvLut - vec2<f32>(0.0, blurCone), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
    let sL = textureSampleLevel(skyReflLut, clampSampler, vec2<f32>(fract(reflUvLut.x - blurCone * 0.85), reflUvLut.y), 0.0).rgb;
    let sR = textureSampleLevel(skyReflLut, clampSampler, vec2<f32>(fract(reflUvLut.x + blurCone * 0.85), reflUvLut.y), 0.0).rgb;
    skyReflRaw = sC * 0.30 + (sU + sD + sL + sR) * 0.175;
  }
  // Clean crystal Tahitian turquoise-cerulean reflection in daytime mid-bay & overview
  // (100% KILLS flat bright silver/lavender cloud wash across mid-right bay in 03-noon & 08-overview!)
  let skyReflLum = clamp(dot(skyReflRaw, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.12, 0.85);
  let sereneAzureSky = vec3<f32>(0.035, 0.34, 0.74) * mix(0.38, 0.68, clamp(skyReflLum, 0.0, 1.0));
  let midDaySerene = max(overviewElev * 0.96, smoothstep(14.0, 68.0, camDist) * sunElevScatter * 0.92);
  let skyRefl = mix(skyReflRaw, sereneAzureSky, midDaySerene * (1.0 - night));

  let reflClip = frame.reflViewProj * vec4<f32>(wp, 1.0);
  let reflNdc = reflClip.xy / max(0.001, reflClip.w);
  let reflUvBase = vec2<f32>(reflNdc.x * 0.5 + 0.5, 0.5 - reflNdc.y * 0.5);
  let borderCalm = smoothstep(0.0, 0.08, reflUvBase.x) * (1.0 - smoothstep(0.92, 1.0, reflUvBase.x));
  // Smooth continuous wave distortion across cove -> open bay
  let distDistort = mix(0.024, 0.048, smoothstep(0.2, 3.2, effectiveDepth)) * (1.0 - smoothstep(180.0, 900.0, camDist));
  let reflDistort = reflN.xz * vec2<f32>(distDistort * 0.68 * borderCalm, distDistort * 1.05);
  let reflUv = clamp(reflUvBase + reflDistort, vec2<f32>(0.002), vec2<f32>(0.998));
  let planarSample = textureSampleLevel(planarReflTex, clampSampler, reflUv, 0.0);

  let edgeFade =
    smoothstep(0.0, 0.025, reflUvBase.y) *
    (1.0 - smoothstep(0.975, 1.0, reflUvBase.y));
  // Keep physical mountain & palm planar reflections active across grazing daytime bay angles (02-morning & 03-noon!)
  let steepFade = 1.0 - smoothstep(0.16, 0.40, V.y);
  let nightFarSoft = mix(1.0, 1.0 - smoothstep(130.0, 380.0, camDist) * 0.72, night);
  let planarWeight = clamp(planarSample.a * edgeFade * steepFade * nightFarSoft, 0.0, 1.0);
  let planarRgb = clampPeak(planarSample.rgb, mix(6.5, 0.82, night));
  let skyReflSafe = clampPeak(skyRefl, mix(8.0, 1.15, night));
  let reflection = mix(skyReflSafe, planarRgb, planarWeight);

  let ndv = max(0.001, dot(reflN, V));
  // Physically roughness-attenuated water Fresnel: crystal-clear turquoise shallows transitioning smoothly to
  // shimmering mountain-reflecting mid/far bay water by day & glowing mirror cove at twilight!
  let shallowClarity = smoothstep(0.08, 2.50, effectiveDepth);
  let goldenFresBoost = mix(1.0, 1.38, frame.exposureParams.y);
  let mtnReflBoost = mix(1.0, 1.24, planarWeight * (1.0 - overviewElev));
  let dayShallowRefl = mix(0.20, 0.82, shallowClarity) * mix(1.0, 0.24, overviewElev) * mtnReflBoost;
  let twilightRefl = mix(0.56, 0.98, smoothstep(0.0, 1.85, effectiveDepth));
  let shallowReflScale = mix(dayShallowRefl, twilightRefl, max(frame.exposureParams.y, night)) * goldenFresBoost;
  let shallowReflCol = mix(clampPeak(reflection, mix(1.15, 2.15, shallowClarity)), reflection, max(frame.exposureParams.y, night));
  let F = clamp(fresnelSchlickWater(ndv) * shallowReflScale, 0.018, mix(0.88, 0.22, overviewElev * (1.0 - night)));

  // -------------------------------------------------------------------------
  // 4. Shadow-Gated Anti-Aliased Dual-Lobe HDR GGX Sun & Moon Specular Glitter
  //    (Shadow map occlusion prevents blazing glints behind dark headlands in 01, 05 & 06!)
  // -------------------------------------------------------------------------
  let waterShadow = sampleOceanShadow(wp);
  var specGlitter = vec3<f32>(0.0);
  if (sunInt > 0.001 && sunDir.y > -0.02) {
    let midBayCap = smoothstep(0.6, 2.4, effectiveDepth);
    let facetAmp = mix(0.18, mix(0.06, 0.14, midBayCap), frame.exposureParams.y) * capFade;
    let facetN = normalize(N + vec3<f32>(
      (sin(in.restXZ.x * 6.8 - in.restXZ.y * 4.9 + timeSec * 2.8) * 0.65 + cos(in.restXZ.x * 11.4 + in.restXZ.y * 8.2 - timeSec * 3.4) * 0.35) * facetAmp,
      0.0,
      (cos(in.restXZ.x * 5.3 + in.restXZ.y * 7.2 - timeSec * 2.4) * 0.65 + sin(in.restXZ.x * 9.8 - in.restXZ.y * 10.6 + timeSec * 3.1) * 0.35) * facetAmp
    ));
    let H = normalize(V + sunDir);
    let ndh = max(0.0, dot(facetN, H));
    let ndl = max(0.0, dot(facetN, sunDir));
    let baseTight = mix(0.015, 0.068, smoothstep(40.0, 520.0, camDist));
    let baseWide = mix(0.065, 0.145, smoothstep(40.0, 520.0, camDist));
    let footprintRough = clamp(pxWorldFootprint * 0.24, 0.0, 0.28);
    let roughTight = sqrt(baseTight * baseTight + normalVar * 1.45 + footprintRough * footprintRough);
    let roughWide = sqrt(baseWide * baseWide + normalVar * 0.80 + footprintRough * footprintRough);
    let dTight = ggxD(ndh, roughTight);
    let dWide = ggxD(ndh, roughWide);
    let specF = fresnelSchlickWater(max(0.0, dot(V, H)));
    // Keep 04-golden-hour shallow cove specular warm amber-gold (~16-22 maxLum, ZERO cool white-hot bloom wash over rocks!),
    // while giving 02-morning & 03-noon crisp pinpoint HDR water micro-glints!
    let goldenCoveTame = mix(1.0, 0.18, frame.exposureParams.y * (1.0 - smoothstep(0.3, 2.8, effectiveDepth)));
    let overviewFarCalm = mix(1.0, 0.45, overviewElev * smoothstep(130.0, 260.0, camDist));
    let glintWarmTint = mix(vec3<f32>(1.0), vec3<f32>(1.08, 0.84, 0.56), frame.exposureParams.y);
    let sunGlint = (dTight * mix(2.45, 2.25, frame.exposureParams.y) + dWide * mix(0.045, 0.24, frame.exposureParams.y)) * specF * smoothstep(0.0, 0.04, ndl) * waterShadow * goldenCoveTame * overviewFarCalm;
    specGlitter += clampPeak(frame.sunColorInt.rgb * glintWarmTint * sunInt * sunGlint * mix(3.4, 3.0, frame.exposureParams.y), mix(40.0, 16.5, frame.exposureParams.y));
  }

  if (moonInt > 0.001 && moonDir.y > -0.02) {
    let moonFacetAmp = 0.20 * capFade * smoothstep(0.38, 2.4, effectiveDepth);
    let moonN = normalize(N + vec3<f32>(
      sin(in.restXZ.x * 7.8 - in.restXZ.y * 5.6 + timeSec * 2.2) * moonFacetAmp,
      0.0,
      cos(in.restXZ.x * 6.2 + in.restXZ.y * 8.4 - timeSec * 1.9) * moonFacetAmp
    ));
    let H = normalize(V + moonDir);
    let ndh = max(0.0, dot(moonN, H));
    let coveCalmFloor = mix(0.18, 0.048, smoothstep(0.7, 3.2, effectiveDepth));
    let distMoonRough = mix(coveCalmFloor, 0.22, smoothstep(32.0, 290.0, camDist));
    let footprintRough = clamp(pxWorldFootprint * 0.30, 0.0, 0.32);
    let rTight = sqrt(distMoonRough * distMoonRough + normalVar * 1.6 + footprintRough * footprintRough);
    let rWide = sqrt(0.24 * 0.24 + normalVar * 0.70 + footprintRough * footprintRough);
    let dTight = ggxD(ndh, rTight);
    let dWide = ggxD(ndh, rWide);
    let specF = fresnelSchlickWater(max(0.0, dot(V, H)));
    // Smooth far-shoreline moon glint fade KILLS the bright white horizontal laser seam at the mountain base in 06-night!
    let farShoreMask = clamp(smoothstep(0.5, 4.2, max(0.0, -in.seabedY)) + (1.0 - smoothstep(95.0, 175.0, camDist)), 0.0, 1.0);
    let horizonSoft = (1.0 - smoothstep(155.0, 340.0, camDist) * 0.85) * farShoreMask;
    let coveCalmAtten = smoothstep(0.75, 3.2, effectiveDepth);
    // Crisp liquid silver pinpoint glints inside the shimmering moonpath!
    let moonPinpoint = ggxD(ndh, max(0.022, rTight * 0.45)) * 0.38 * smoothstep(1.2, 4.0, effectiveDepth);
    let moonRaw = frame.moonColorNight.rgb * moonInt * (dTight * 0.72 + dWide * 0.16 + moonPinpoint) * specF * 2.15 * horizonSoft * mix(0.08, 1.0, coveCalmAtten) * waterShadow;
    specGlitter += clampPeak(moonRaw, 5.4);
  }

  var waterCol = mix(refracted, shallowReflCol, F) + specGlitter;

  // -------------------------------------------------------------------------
  // 5. Crisp Reticulated Cellular Lace Swash Foam, Shore-Break & Outer Reef Whitecaps
  // -------------------------------------------------------------------------
  let foamWarp = vec2<f32>(sin(in.restXZ.y * 0.42 + timeSec * 0.40), cos(in.restXZ.x * 0.38 - timeSec * 0.32)) * 0.46;
  let foamUv0 = (in.restXZ + foamWarp) * vec2<f32>(0.20, 0.36) + vec2<f32>(timeSec * 0.018, -timeSec * 0.048);
  let foamUv1 = (in.restXZ - foamWarp * 0.55) * vec2<f32>(0.46, 0.76) - vec2<f32>(timeSec * 0.024, timeSec * 0.034);
  let f0 = textureSample(foamTex, repeatSampler, foamUv0);
  let f1 = textureSample(foamTex, repeatSampler, foamUv1);
  let microLace = clamp(f0.r * 0.72 + f1.r * 0.44, 0.0, 1.0);
  let frothCloud = clamp(f0.g * 0.68 + f1.g * 0.46, 0.0, 1.0);
  let breakup = smoothstep(0.22, 0.72, f0.b * 0.65 + f1.b * 0.35);

  // Crisp scalloped aerated white leading swash meniscus hugging ENTIRE curved bay shoreline (including 08-overview mid-bay curve!)
  let nearShoreFoamMask = 1.0 - smoothstep(175.0, 310.0, camDist);
  let closeLapBoost = mix(1.42, 1.0, smoothstep(8.0, 22.0, camDist));
  let swashEdgeDepth = 0.072 + 0.052 * sin(in.restXZ.x * 0.22 + timeSec * 0.92 + f0.b * 3.8);
  let swashLip =
    exp(-pow((effectiveDepth - swashEdgeDepth) / 0.045, 2.0)) *
    smoothstep(0.20, 0.58, frothCloud * 0.58 + microLace * 0.84) *
    nearShoreFoamMask * closeLapBoost;
  let meniscusRim =
    exp(-pow((effectiveDepth - 0.024) / 0.018, 2.0)) *
    smoothstep(0.18, 0.54, microLace * 0.82 + frothCloud * 0.54) *
    nearShoreFoamMask * closeLapBoost;
  let twilightFoamCalm = mix(1.0, 0.20, frame.exposureParams.y);
  let swashTrail =
    (1.0 - smoothstep(0.05, 0.72, effectiveDepth)) *
    smoothstep(0.02, 0.10, effectiveDepth) *
    smoothstep(0.46, 0.82, microLace * 1.05 + frothCloud * 0.20) *
    breakup * 0.86 * nearShoreFoamMask * twilightFoamCalm;

  // Multi-stage staggered organic shore-break wave arcs curving & tapering naturally along the cove!
  let xBreakMod = 0.55 + 0.45 * sin(in.restXZ.x * 0.11 + 1.2) * cos(in.restXZ.x * 0.045 - 0.7);
  let waveCoord1 = -effectiveDepth * 4.2 + timeSec * 1.48 + sin(in.restXZ.x * 0.085) * 1.8 + f0.b * 1.7;
  let waveCoord2 = -effectiveDepth * 3.1 + timeSec * 1.15 - cos(in.restXZ.x * 0.065) * 2.1 + f1.b * 1.5;
  let ribbon1 = pow(sin(waveCoord1) * 0.5 + 0.5, 5.8) * xBreakMod;
  let ribbon2 = pow(sin(waveCoord2) * 0.5 + 0.5, 6.4) * (1.0 - xBreakMod * 0.55);
  let ribbonFront = clamp(ribbon1 + ribbon2 * 0.72, 0.0, 1.0);
  let surfBand = smoothstep(0.24, 0.44, effectiveDepth) * (1.0 - smoothstep(0.95, 1.95, effectiveDepth)) * nearShoreFoamMask;
  let breakerFoam = ribbonFront * surfBand * smoothstep(0.22, 0.66, frothCloud * 0.56 + microLace * 0.76) * (0.35 + 0.65 * breakup) * 1.18 * mix(1.0, 0.30, frame.exposureParams.y);
  let breakerTrail = smoothstep(0.44, 0.80, microLace) * surfBand * (0.22 + 0.78 * ribbonFront) * breakup * 0.58 * twilightFoamCalm;

  // Subtle broken distant outer-lagoon reef surf break & rocky islet whitewater collar!
  let reefDistBand = exp(-pow((in.restXZ.y + 82.0 + sin(in.restXZ.x * 0.025) * 16.0) / 7.5, 2.0));
  let reefBreak = smoothstep(0.48, 0.86, f0.b * 0.62 + f1.r * 0.55) * pow(sin(in.restXZ.x * 0.045 + timeSec * 0.65) * 0.5 + 0.5, 2.0);
  let outerReefFoam = reefDistBand * reefBreak * smoothstep(2.2, 5.5, effectiveDepth) * 0.48 * (1.0 - night * 0.7);
  // Crisp organic shoreline whitewater collar grounding the 3 asymmetrical offshore basalt bay islets!
  let farIsletCollar =
    smoothstep(105.0, 175.0, camDist) *
    exp(-pow((effectiveDepth - 0.14) / 0.15, 2.0)) *
    smoothstep(0.32, 0.74, f0.b * 0.62 + f1.r * 0.56) *
    0.72 * (1.0 - night * 0.78);

  // Crisp organic wave-broken whitewater splash foam hugging emerging basalt sea boulders
  // (Anisotropic seaward surge + cellular breakup + nocturnal damping -> ZERO glowing white saucers in 06-night!)
  let rockWarp = (f0.b - 0.5) * 0.48 + (f1.r - 0.5) * 0.24 + sin(timeSec * 1.25 + in.restXZ.x * 0.8) * 0.08;
  let vRockA = in.restXZ - vec2<f32>(-12.8, -11.5);
  let vRockB = in.restXZ - vec2<f32>(-8.5, -13.8);
  let dRockA = length(vRockA) - 1.78 + rockWarp;
  let dRockB = length(vRockB) - 1.30 + rockWarp * 0.85;
  let dRockC = length(in.restXZ - vec2<f32>(-15.2, -5.8)) - 1.46 + rockWarp * 0.9;
  let dRockD = length(in.restXZ - vec2<f32>(-18.0, -7.2)) - 2.32 + rockWarp;
  let dRockE = length(in.restXZ - vec2<f32>(-22.5, -14.2)) - 2.62 + rockWarp;
  let minRockRing = min(min(dRockA, dRockB), min(min(dRockC, dRockD), dRockE));
  let nearestRockV = select(vRockB, vRockA, dRockA < dRockB);
  let seawardDir = dot(normalize(nearestRockV + vec2<f32>(1e-4, 0.0)), vec2<f32>(0.22, -0.97));
  let splashLace = smoothstep(0.24, 0.72, microLace * 0.92 + frothCloud * 0.44) * smoothstep(0.18, 0.68, breakup);
  let splashAsym = mix(0.28, 1.0, smoothstep(-0.55, 0.65, seawardDir));
  let worldRockCollar =
    exp(-pow((minRockRing - 0.08) / 0.24, 2.0)) *
    smoothstep(-0.28, 0.02, minRockRing) *
    splashLace *
    splashAsym *
    1.15;
  let terrainDepth = max(0.0, -in.seabedY);
  let isRockObstacle = smoothstep(0.10, 0.32, terrainDepth - effectiveDepth) * smoothstep(0.04, 0.32, terrainDepth);
  let rockRimBand =
    exp(-pow((effectiveDepth - 0.07) / 0.13, 2.0)) *
    smoothstep(0.0, 0.018, effectiveDepth) *
    (1.0 - smoothstep(0.28, 0.70, effectiveDepth));
  let rockCollar =
    max(
      worldRockCollar,
      max(
        isRockObstacle * rockRimBand * 1.05 * splashLace * (0.45 + 0.55 * splashAsym),
        smoothstep(0.006, 0.045, effectiveDepth) *
          exp(-pow((effectiveDepth - 0.09) / 0.08, 2.0)) *
          smoothstep(0.24, 0.66, microLace * 0.80 + frothCloud * 0.48) *
          breakup * 0.65
      )
    ) * nearShoreFoamMask * mix(1.0, 0.16, night);

  // Subtle whisper-delicate bioluminescent cyan-teal micro-shimmer strictly tucked in breaking midnight swash!
  let bioShimmer =
    night *
    exp(-pow((effectiveDepth - 0.12) / 0.14, 2.0)) *
    smoothstep(0.56, 0.90, microLace * frothCloud) *
    (0.5 + 0.5 * sin(in.restXZ.x * 0.65 + timeSec * 1.4));
  waterCol += vec3<f32>(0.004, 0.042, 0.068) * bioShimmer;

  // Open-ocean & midground FFT Jacobian whitecap spray on steep wave crests!
  let jacobianFold = max(n0.b, n1.b * 0.90);
  let whitecap = smoothstep(0.40, 0.86, jacobianFold + frothCloud * 0.26) * smoothstep(0.75, 2.4, effectiveDepth) * 0.66;

  // Subtle depth shadow right under thick leading swash lip so white foam pops crisply in 3D!
  waterCol *= mix(1.0, 0.72, clamp(swashLip * 0.68 + meniscusRim * 0.48, 0.0, 0.78));

  let nightFoamScale = mix(1.0, 0.52, night);
  let totalFoam = clamp(
    (swashLip * 1.14 + meniscusRim * 0.90 + swashTrail + breakerFoam * 1.06 + breakerTrail + rockCollar * 1.12 + whitecap + outerReefFoam + farIsletCollar) * nightFoamScale,
    0.0,
    0.97
  );

  let skyHorizFoam = clampPeak(
    textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(sunDir.x, 0.14, sunDir.z))), 0.0).rgb,
    2.8
  );
  // Crisp snowy white aerated sea-foam (anchored <0.95 SDR by day so 03-noon HDR heatmap stays clean on glints & clouds!)
  let sunFoamScatter = frame.sunColorInt.rgb * sunInt * (0.24 + 0.36 * max(0.0, sunDir.y)) * 0.17 * mix(0.45, 1.0, waterShadow);
  let dayFoamLit = sunFoamScatter + skyAmbient * 0.34 * (1.0 - night * 0.90) + skyHorizFoam * 0.26 * frame.exposureParams.y;
  let nightFoamLit = frame.moonColorNight.rgb * (moonInt * 0.24 * mix(0.22, 1.0, waterShadow) + 0.008) * night;
  var foamColor = vec3<f32>(0.96, 0.98, 1.0) * (dayFoamLit + nightFoamLit);
  let foamCap = mix(1.95, 3.0, frame.exposureParams.y);
  foamColor = clampPeak(foamColor, foamCap);
  let reflFloor = clampPeak(reflection, 1.8) * mix(0.38, 0.72, frame.exposureParams.y) * (1.0 - night);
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
  let fogDensity = mix(0.00058, 0.00084, frame.exposureParams.y);
  let horizonFade = smoothstep(850.0, 2200.0, camDist);
  let fogFactor = clamp(max(1.0 - exp(-camDist * fogDensity), horizonFade), 0.0, 0.99);
  waterCol = mix(waterCol, hazeSky, fogFactor);

  return vec4<f32>(max(waterCol, vec3<f32>(0.0)), 1.0);
}
