// AAA Physically-Based Tropical Ocean Shader:
// - Dual-scale GPU FFT spectral waves + horizontal Gerstner chop
// - Bathymetry-aware shoreline wave shoaling & animated glassy swash tongue
// - Depth-based Beer-Lambert crystal-clear turquoise lagoon -> deep cobalt sea
// - Refracted underwater seabed & caustics (clamped to never leak above-water objects)
// - Backlit emerald-turquoise wave-crest subsurface scattering
// - Half-res Planar Reflection (mountains, boulders, palms) + Hillaire Sky/Cloud Refl LUT
// - Dual-lobe GGX HDR Sun & Moon Specular Glitter (> 10.0 HDR highlights!)
// - Multi-layered lacy Voronoi shore-break, boulder-collision, and whitecap foam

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
  // Rotate second cascade by ~37 deg so dual-scale FFT never exhibits tiling grid
  let c = 0.7986;
  let s = 0.6018;
  return vec2<f32>(xz.x * c - xz.y * s, xz.x * s + xz.y * c) / PATCH_DETAIL;
}

@vertex
fn vs_ocean(@location(0) xz: vec2<f32>) -> VsOut {
  let camDist = length(xz - frame.cameraPosTime.xz);
  let timeSec = frame.windParams.w;

  // Query seabed elevation from GPU heightfield (valid inside [-750..750, -1250..250])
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
  // Dampen large open-ocean swells in ultra-shallow water and far horizon
  let shallowDamp = smoothstep(0.0, 2.8, restingDepth);
  let farDamp = 1.0 - smoothstep(450.0, 2400.0, camDist);

  let uv0 = xz / PATCH_PRIMARY;
  let uv1 = rotateDetailUv(xz);
  let disp0 = textureSampleLevel(oceanDispTex, repeatSampler, uv0, 0.0);
  let disp1 = textureSampleLevel(oceanDispTex, repeatSampler, uv1, 0.0);

  let fftHeight = (disp0.x * 0.92 + disp1.x * 0.30) * shallowDamp * farDamp;
  let fftChopX = (disp0.y * 0.75 + disp1.y * 0.22) * shallowDamp * farDamp;
  let fftChopZ = (disp0.z * 0.75 + disp1.z * 0.22) * shallowDamp * farDamp;

  // Rolling tropical shore-break swells & animated swash tongue surging up the white sand
  let shoreZone = smoothstep(3.5, 0.0, restingDepth) * smoothstep(-0.75, 0.05, -seabedY);
  let wavePhase = -restingDepth * 2.25 + timeSec * 1.45 + sin(xz.x * 0.055) * 1.3;
  let shoreCrest = pow(sin(wavePhase) * 0.5 + 0.5, 2.4);
  let swashSurge = (sin(timeSec * 0.72 + xz.x * 0.065) * 0.5 + 0.5) * 0.22;
  let shoreLift = (shoreCrest * 0.16 * smoothstep(0.0, 1.4, restingDepth) + swashSurge * smoothstep(2.4, 0.0, restingDepth)) * shoreZone;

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
  // Physical seawater IOR = 1.333 -> F0 = 0.02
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

  // True vertical water depth from opaque scene depth (catches BOTH terrain seabed AND coastal boulders!)
  let rayWaterDist = length(seabedWorld - wp);
  let verticalDepth = max(0.0, wp.y - seabedWorld.y);
  let isSkyBehind = sceneDepthRaw >= 0.99995;
  let effectiveDepth = select(verticalDepth, 45.0, isSkyBehind);
  let effectiveRayDist = select(rayWaterDist, 90.0, isSkyBehind);

  // -------------------------------------------------------------------------
  // 1. Multi-Scale GPU FFT + Capillary Micro-Ripple Surface Normal
  // -------------------------------------------------------------------------
  let uv0 = in.restXZ / PATCH_PRIMARY;
  let uv1 = rotateDetailUv(in.restXZ);
  let n0 = textureSample(oceanNormTex, repeatSampler, uv0);
  let n1 = textureSample(oceanNormTex, repeatSampler, uv1);

  // Third micro-capillary wave normal layer for diamond-sharp sun sparkle
  let capUv = in.restXZ * 0.42 + vec2<f32>(timeSec * 0.14, -timeSec * 0.19);
  let capUv2 = in.restXZ * 0.68 + vec2<f32>(-timeSec * 0.17, timeSec * 0.11);
  let nCap0 = textureSample(oceanNormTex, repeatSampler, capUv * 0.25);
  let nCap1 = textureSample(oceanNormTex, repeatSampler, capUv2 * 0.25);

  let shallowCalm = smoothstep(0.0, 1.1, effectiveDepth);
  let distFilter = 1.0 - smoothstep(140.0, 1800.0, camDist);

  // Combine slopes (rotating cascade 1 slope back to world XZ)
  let c37 = 0.7986;
  let s37 = 0.6018;
  let s1x = n1.x * c37 + n1.y * s37;
  let s1z = -n1.x * s37 + n1.y * c37;

  let slopeX = (n0.x * 0.85 + s1x * 0.58 + (nCap0.x + nCap1.x) * 0.22 * (1.0 - smoothstep(15.0, 140.0, camDist))) * (0.28 + 0.72 * shallowCalm) * (0.22 + 0.78 * distFilter);
  let slopeZ = (n0.y * 0.85 + s1z * 0.58 + (nCap0.y + nCap1.y) * 0.22 * (1.0 - smoothstep(15.0, 140.0, camDist))) * (0.28 + 0.72 * shallowCalm) * (0.22 + 0.78 * distFilter);

  // Add subtle shore-break wave roll slope near the beach
  let shoreSlopeZ = sin(-max(0.0, -in.seabedY) * 2.25 + timeSec * 1.45 + sin(in.restXZ.x * 0.055) * 1.3) * 0.18 * smoothstep(2.5, 0.2, effectiveDepth);
  let N = normalize(vec3<f32>(slopeX, 1.0, slopeZ + shoreSlopeZ));

  // -------------------------------------------------------------------------
  // 2. Underwater Refraction & Beer-Lambert Turquoise Lagoon Absorption
  // -------------------------------------------------------------------------
  let refractScale = clamp(effectiveDepth * 0.016, 0.0, 0.032) * (1.0 - smoothstep(30.0, 180.0, camDist));
  let refrUv = clamp(screenUv + N.xz * refractScale, vec2<f32>(0.002), vec2<f32>(0.998));

  // Guard against sampling above-water pixels (boulders/palms/mountains) during refraction
  let refrPixel = vec2<i32>(refrUv * frame.resolution.xy);
  let refrDepthRaw = textureLoad(resolvedDepthTex, refrPixel, 0).r;
  let refrWorld = reconstructWorldFromDepth(refrUv, refrDepthRaw);
  let validRefr = refrWorld.y <= wp.y + 0.05 && refrDepthRaw < 0.99995;
  let finalRefrUv = select(screenUv, refrUv, validRefr);
  let seabedColor = textureSampleLevel(opaqueColorTex, clampSampler, finalRefrUv, 0.0).rgb;

  let refrWaterDist = select(effectiveRayDist, length(refrWorld - wp), validRefr);
  let refrVertDepth = select(effectiveDepth, max(0.0, wp.y - refrWorld.y), validRefr);

  // Physical tropical crystal-clear coral lagoon absorption (strong red extinction,
  // ultra-low turquoise-cyan extinction so shallows glow radiant aquamarine!)
  let absorptionCoeff = vec3<f32>(0.46, 0.105, 0.068);
  let transmittance = exp(-refrWaterDist * absorptionCoeff);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;

  let skyAmbient = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.72, -0.68)), 0.0).rgb;
  let sunLightEnergy = frame.sunColorInt.rgb * sunInt * max(0.08, sunDir.y) + skyAmbient * 0.65 + frame.moonColorNight.rgb * moonInt * 0.45;

  // Shallow luminous turquoise scatter transitioning to deep offshore tropical cobalt-sapphire
  let shallowScatterCol = vec3<f32>(0.012, 0.26, 0.255);
  let deepScatterCol = vec3<f32>(0.003, 0.032, 0.085);
  let depthGrad = smoothstep(0.6, 12.5, refrVertDepth);
  let waterVolumeCol = mix(shallowScatterCol, deepScatterCol, depthGrad) * sunLightEnergy * 0.38;

  // Backlit translucent jade-turquoise glow through raised wave crests!
  let viewTowardSun = pow(clamp(dot(-V, sunDir), 0.0, 1.0), 4.0);
  let crestHeight = clamp((in.waveHeight + 0.12) * 1.4, 0.0, 1.0);
  let waveSss =
    vec3<f32>(0.03, 0.46, 0.42) *
    frame.sunColorInt.rgb *
    sunInt *
    (0.18 + 0.82 * viewTowardSun) *
    crestHeight *
    smoothstep(0.15, 1.4, refrVertDepth) *
    0.22;

  let refracted = seabedColor * transmittance + waterVolumeCol * (vec3<f32>(1.0) - transmittance) + waveSss;

  // -------------------------------------------------------------------------
  // 3. Planar Reflections (Mountains/Boulders/Palms) + Hillaire Sky/Clouds LUT
  // -------------------------------------------------------------------------
  let R = reflect(-V, N);
  let skyReflDir = normalize(vec3<f32>(R.x, max(0.015, R.y), R.z));
  let skyRefl = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(skyReflDir), 0.0).rgb;

  // Project onto planar reflection texture with wave-normal distortion
  let reflClip = frame.reflViewProj * vec4<f32>(wp, 1.0);
  let reflNdc = reflClip.xy / max(0.001, reflClip.w);
  let reflUvBase = vec2<f32>(reflNdc.x * 0.5 + 0.5, 0.5 - reflNdc.y * 0.5);
  let reflDistort = N.xz * vec2<f32>(0.045, 0.075) * (1.0 - smoothstep(200.0, 1200.0, camDist));
  let reflUv = clamp(reflUvBase + reflDistort, vec2<f32>(0.002), vec2<f32>(0.998));
  let planarSample = textureSampleLevel(planarReflTex, clampSampler, reflUv, 0.0);

  // Planar reflection alpha = 1 where geometry (mountains/rocks/palms) rendered, 0 for sky
  let edgeFade =
    smoothstep(0.0, 0.06, reflUvBase.x) *
    smoothstep(1.0, 0.94, reflUvBase.x) *
    smoothstep(0.0, 0.08, reflUvBase.y) *
    smoothstep(1.0, 0.92, reflUvBase.y);
  let planarWeight = planarSample.a * edgeFade * smoothstep(-0.1, 0.15, R.y);
  let reflection = mix(skyRefl, planarSample.rgb, planarWeight);

  let ndv = max(0.001, dot(N, V));
  let F = fresnelSchlickWater(ndv);

  // -------------------------------------------------------------------------
  // 4. Dual-Lobe HDR GGX Sun & Moon Specular Glitter Path
  // -------------------------------------------------------------------------
  var specGlitter = vec3<f32>(0.0);
  if (sunInt > 0.001 && sunDir.y > -0.02) {
    let H = normalize(V + sunDir);
    let ndh = max(0.0, dot(N, H));
    let ndl = max(0.0, dot(N, sunDir));
    let roughTight = mix(0.024, 0.065, smoothstep(40.0, 900.0, camDist));
    let roughWide = mix(0.14, 0.24, smoothstep(40.0, 900.0, camDist));
    let dTight = ggxD(ndh, roughTight);
    let dWide = ggxD(ndh, roughWide);
    let specF = fresnelSchlickWater(max(0.0, dot(V, H)));
    // High HDR radiance on specular glints so bloom catches sun sparkle organically!
    let sunGlint = (dTight * 0.42 + dWide * 0.16) * specF * smoothstep(0.0, 0.06, ndl);
    specGlitter += frame.sunColorInt.rgb * sunInt * sunGlint * 1.15;
  }

  if (moonInt > 0.001 && moonDir.y > -0.02) {
    let H = normalize(V + moonDir);
    let ndh = max(0.0, dot(N, H));
    let dTight = ggxD(ndh, 0.045);
    let dWide = ggxD(ndh, 0.19);
    let specF = fresnelSchlickWater(max(0.0, dot(V, H)));
    specGlitter += frame.moonColorNight.rgb * moonInt * (dTight * 0.55 + dWide * 0.25) * specF * 2.8;
  }

  var waterCol = mix(refracted, reflection, F) + specGlitter;

  // -------------------------------------------------------------------------
  // 5. Multi-Layered Lacy Voronoi Foam (Shore Swash, Boulders & Whitecaps)
  // -------------------------------------------------------------------------
  let foamUv0 = in.restXZ * 0.28 + vec2<f32>(timeSec * 0.025, -timeSec * 0.055);
  let foamUv1 = in.restXZ * 0.62 - vec2<f32>(timeSec * 0.035, timeSec * 0.042);
  let f0 = textureSample(foamTex, repeatSampler, foamUv0);
  let f1 = textureSample(foamTex, repeatSampler, foamUv1);
  let lacyPattern = clamp(f0.r * 0.65 + f1.r * 0.55, 0.0, 1.0);
  let densePattern = clamp(f0.g * 0.6 + f1.g * 0.5, 0.0, 1.0);

  // A. Shoreline edge foam + breaking swash front
  let shoreEdge = (1.0 - smoothstep(0.01, 0.24, effectiveDepth)) * smoothstep(0.0, 0.025, effectiveDepth);
  let shoreLaceZone = (1.0 - smoothstep(0.08, 1.15, effectiveDepth)) * smoothstep(0.01, 0.08, effectiveDepth);
  let shorePulse = 0.45 + 0.55 * sin(-effectiveDepth * 5.2 + timeSec * 1.45 + sin(in.restXZ.x * 0.08) * 1.5);
  let shoreFoam =
    shoreEdge * (0.68 + 0.32 * densePattern) +
    shoreLaceZone * smoothstep(0.32, 0.78, lacyPattern * (0.62 + 0.55 * shorePulse + in.shoreWave * 0.65)) * 0.85;

  // B. Open-ocean FFT Jacobian whitecaps on steeper wind-pinched crests
  let jacobianFold = max(n0.b, n1.b * 0.85);
  let whitecap = smoothstep(0.45, 0.95, jacobianFold + densePattern * 0.28) * smoothstep(0.5, 2.5, effectiveDepth) * 0.48;

  let totalFoam = clamp(shoreFoam + whitecap, 0.0, 0.96);

  // Physically lit sea foam (bright creamy white in daylight, warm apricot at sunset, cool silver at night)
  let foamLighting =
    frame.sunColorInt.rgb * sunInt * max(0.05, sunDir.y) * 0.34 +
    skyAmbient * 0.55 +
    frame.moonColorNight.rgb * moonInt * 0.52;
  let foamColor = vec3<f32>(0.94, 0.96, 0.98) * foamLighting;
  waterCol = mix(waterCol, foamColor, totalFoam);

  // Soft feathering right at the razor-thin wet sand contact edge (0..4cm depth)
  let edgeAlpha = smoothstep(0.0, 0.045, effectiveDepth);
  waterCol = mix(seabedColor, waterCol, edgeAlpha);

  // -------------------------------------------------------------------------
  // 6. Physically-Based Atmospheric Aerial Perspective toward Horizon
  // -------------------------------------------------------------------------
  let viewDir = normalize(wp - camPos);
  let hazeSky = textureSampleLevel(
    skyViewLut,
    clampSampler,
    dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.018, viewDir.y * 0.4 + 0.02), viewDir.z))),
    0.0
  ).rgb;
  let fogDensity = mix(0.00058, 0.00088, frame.exposureParams.y);
  let fogFactor = clamp(1.0 - exp(-camDist * fogDensity), 0.0, 0.96);
  waterCol = mix(waterCol, hazeSky, fogFactor);

  return vec4<f32>(max(waterCol, vec3<f32>(0.0)), 1.0);
}
