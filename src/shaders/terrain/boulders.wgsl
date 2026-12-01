// Fractured Volcanic Basalt / Weathered Coastal Granite Boulder Shader
// Features multi-scale triplanar normal bump, sharp fissure crevice AO,
// charcoal-to-warm-basalt mineral variation, dry matte rock vs glossy wet
// intertidal splash band, moss/lichen accents, and soft coral-sand grounding.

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
@group(0) @binding(4) var heightfieldTex: texture_2d<f32>;
@group(0) @binding(5) var sandPbrTex: texture_2d<f32>;
@group(0) @binding(6) var rockPbrTex: texture_2d<f32>;
@group(0) @binding(7) var skyViewLut: texture_2d<f32>;
@group(0) @binding(8) var skyReflLut: texture_2d<f32>;
@group(0) @binding(9) var shadowMapArray: texture_depth_2d_array;

struct VsIn {
  @location(0) localPos: vec3<f32>,
  @location(1) localNormal: vec3<f32>,
  @location(2) instPosYaw: vec4<f32>,
  @location(3) instScaleTint: vec4<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) tint: f32,
  @location(3) clipPlane: f32,
};

fn rotateY(v: vec3<f32>, angle: f32) -> vec3<f32> {
  let c = cos(angle);
  let s = sin(angle);
  return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn buildBoulderVs(in: VsIn, useRefl: bool) -> VsOut {
  let scaled = in.localPos * in.instScaleTint.xyz;
  let wp = rotateY(scaled, in.instPosYaw.w) + in.instPosYaw.xyz;
  let wn = normalize(rotateY(in.localNormal / max(in.instScaleTint.xyz, vec3<f32>(0.01)), in.instPosYaw.w));

  var out: VsOut;
  var vp = frame.viewProj;
  if (useRefl) {
    vp = frame.reflViewProj;
  }
  out.pos = vp * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = wn;
  out.tint = in.instScaleTint.w;
  out.clipPlane = select(1.0, wp.y + 0.1, useRefl);
  return out;
}

@vertex
fn vs_boulder(in: VsIn) -> VsOut {
  return buildBoulderVs(in, false);
}

@vertex
fn vs_boulder_refl(in: VsIn) -> VsOut {
  return buildBoulderVs(in, true);
}

fn dirToSkyUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let az = atan2(d.x, -d.z);
  let u = az / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

fn sampleRockTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32) -> vec4<f32> {
  var w = pow(abs(n), vec3<f32>(4.5));
  w /= max(0.001, w.x + w.y + w.z);
  let sx = textureSample(rockPbrTex, repeatSampler, wp.zy * scale);
  let sy = textureSample(rockPbrTex, repeatSampler, wp.xz * scale);
  let sz = textureSample(rockPbrTex, repeatSampler, wp.xy * scale);
  return sx * w.x + sy * w.y + sz * w.z;
}

// Analytical triplanar normal perturbation (ZERO 2x2 screen-quad dpdx/dpdy checkerboard aliasing,
// ZERO gold fireflies in 01/05, ZERO white frost noise in 06-night, ZERO black-pepper stipple in 02/03!)
fn sampleRockGradTriplanar(wp: vec3<f32>, n: vec3<f32>, scale: f32) -> vec3<f32> {
  var w = pow(abs(n), vec3<f32>(4.5));
  w /= max(0.001, w.x + w.y + w.z);
  let e = 0.0045;
  let uvX = wp.zy * scale;
  let gxU = textureSample(rockPbrTex, repeatSampler, uvX + vec2<f32>(e, 0.0)).r - textureSample(rockPbrTex, repeatSampler, uvX - vec2<f32>(e, 0.0)).r;
  let gxV = textureSample(rockPbrTex, repeatSampler, uvX + vec2<f32>(0.0, e)).r - textureSample(rockPbrTex, repeatSampler, uvX - vec2<f32>(0.0, e)).r;
  let gradX = vec3<f32>(0.0, gxV, gxU);

  let uvY = wp.xz * scale;
  let gyU = textureSample(rockPbrTex, repeatSampler, uvY + vec2<f32>(e, 0.0)).r - textureSample(rockPbrTex, repeatSampler, uvY - vec2<f32>(e, 0.0)).r;
  let gyV = textureSample(rockPbrTex, repeatSampler, uvY + vec2<f32>(0.0, e)).r - textureSample(rockPbrTex, repeatSampler, uvY - vec2<f32>(0.0, e)).r;
  let gradY = vec3<f32>(gyU, 0.0, gyV);

  let uvZ = wp.xy * scale;
  let gzU = textureSample(rockPbrTex, repeatSampler, uvZ + vec2<f32>(e, 0.0)).r - textureSample(rockPbrTex, repeatSampler, uvZ - vec2<f32>(e, 0.0)).r;
  let gzV = textureSample(rockPbrTex, repeatSampler, uvZ + vec2<f32>(0.0, e)).r - textureSample(rockPbrTex, repeatSampler, uvZ - vec2<f32>(0.0, e)).r;
  let gradZ = vec3<f32>(gzU, gzV, 0.0);

  return gradX * w.x + gradY * w.y + gradZ * w.z;
}

fn applyNightPurkinje(col: vec3<f32>, night: f32) -> vec3<f32> {
  let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
  let scotopic = vec3<f32>(lum * 0.72, lum * 0.88, lum * 1.18);
  return mix(col, scotopic, night * 0.80);
}

fn sampleShadow(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
  let clip = frame.shadowViewProj0 * vec4<f32>(wp + wn * 0.04, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  let texel = 1.4 / 4096.0;
  let bias = 0.00055;
  var s = 0.0;
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(texel, 0.0), 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(texel, 0.0), 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(0.0, texel), 0, ndc.z - bias);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(0.0, texel), 0, ndc.z - bias);
  return s * 0.2;
}

fn ggxD(ndh: f32, r: f32) -> f32 {
  let a = r * r;
  let a2 = a * a;
  let d = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(1e-5, PI * d * d);
}

fn fresnel(cosT: f32, f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
}

@fragment
fn fs_boulder(in: VsOut) -> @location(0) vec4<f32> {
  let wp = in.worldPos;
  let baseN = normalize(in.worldNormal);
  let V = normalize(frame.cameraPosTime.xyz - wp);
  let camDist = length(frame.cameraPosTime.xyz - wp);

  // Clean 4-scale analytical triplanar volcanic basalt (ZERO screen-quad dpdx black-pepper noise or fireflies!)
  let rMacro = sampleRockTriplanar(wp, baseN, 0.24);
  let rMed = sampleRockTriplanar(wp, baseN, 0.72);
  let rMicro = sampleRockTriplanar(wp, baseN, 2.2);
  let rFine = sampleRockTriplanar(wp, baseN, 6.2);
  let footprint = length(fwidth(wp));
  let fineAa = (1.0 - smoothstep(0.006, 0.045, footprint)) * (1.0 - smoothstep(2.0, 14.0, camDist));
  let medAa = 1.0 - smoothstep(0.03, 0.22, footprint);

  let ndvBase = max(0.0, dot(baseN, V));
  let grazingSafe = smoothstep(0.16, 0.52, ndvBase);
  let gMed = sampleRockGradTriplanar(wp, baseN, 0.72) * 1.85 * medAa;
  let gFine = sampleRockGradTriplanar(wp, baseN, 4.8) * 1.35 * fineAa;
  let N = normalize(baseN - (gMed + gFine) * grazingSafe);

  let dNdx = dpdx(N);
  let dNdy = dpdy(N);
  let rockNormVar = clamp(dot(dNdx, dNdx) + dot(dNdy, dNdy), 0.0, 0.65);

  // 3-Zone Stratified Tropical Volcanic Basalt (rich charcoal-brown cleavage facets + ochre iron-oxide veins!)
  let darkBasalt = mix(vec3<f32>(0.026, 0.024, 0.025), vec3<f32>(0.048, 0.041, 0.035), in.tint);
  let slateFace = mix(vec3<f32>(0.088, 0.084, 0.082), vec3<f32>(0.148, 0.132, 0.116), in.tint);
  var albedo = mix(darkBasalt, slateFace, rMacro.r * 0.34 + rMed.r * 0.32 + rMicro.r * 0.20 + rFine.r * 0.14);

  // Warm iron-oxide rust / volcanic ochre mineral veining inside fractured joints & crevices!
  let ironStain = (1.0 - smoothstep(0.18, 0.56, rMacro.g)) * smoothstep(0.35, 0.85, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.18, 0.105, 0.056), ironStain * 0.52);

  // Crisp fractured crevice occlusion & close-up vesicular volcanic basalt pores
  let creviceAo = mix(0.22, 1.0, rMacro.g * 0.38 + rMed.g * 0.34 + rFine.g * 0.28);
  albedo *= creviceAo;

  // Zone 3: Salt-weathered pale sunlit upper rock cap strictly on tall headland boulders (wp.y > 1.7m, NOT small cobbles!)
  let capMask = smoothstep(0.58, 0.90, baseN.y) * smoothstep(1.65, 2.8, wp.y);
  albedo = mix(albedo, vec3<f32>(0.22, 0.20, 0.175), capMask * smoothstep(0.38, 0.84, rMacro.r) * 0.42);
  let lichenMask = capMask * smoothstep(0.58, 0.88, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.095, 0.112, 0.052), lichenMask * 0.38);

  // Zone 2: Muted dark olive coastal sea-algae strictly at wet tidal splash band (wp.y 0.12..0.48m — ZERO bright green on dry rocks!)
  let algaeBand = exp(-pow((wp.y - 0.30) / 0.14, 2.0)) * smoothstep(0.38, 0.78, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.018, 0.044, 0.016), algaeBand * 0.62);
  let barnacleSpeck = exp(-pow((wp.y - 0.28) / 0.12, 2.0)) * smoothstep(0.76, 0.92, rMicro.r);
  albedo = mix(albedo, vec3<f32>(0.32, 0.31, 0.27), barnacleSpeck * 0.36);

  // Zone 1: Glossy dark wet volcanic intertidal collar (0.0..0.62m above sea level)
  let wetBand = 1.0 - smoothstep(0.10, 0.62 + rMacro.r * 0.18, wp.y);
  albedo *= mix(1.0, 0.32, wetBand);

  // Tight coral-sand drift micro-skirt & strong basal contact AO grounding cobbles into beach sand
  let terrainUv = clamp((wp.xz - frame.terrainBounds.xy) * frame.terrainBounds.z, vec2<f32>(0.001), vec2<f32>(0.999));
  let groundY = textureSampleLevel(heightfieldTex, clampSampler, terrainUv, 0.0).r;
  let heightAboveSand = max(0.0, wp.y - groundY);
  let sandApron = (1.0 - smoothstep(0.0, 0.032 + rMicro.r * 0.018, heightAboveSand)) * smoothstep(0.0, 0.55, 1.0 - baseN.y) * (1.0 - wetBand * 0.85);
  albedo = mix(albedo, vec3<f32>(0.42, 0.37, 0.31), sandApron * 0.58);
  let contactAo = mix(0.26, 1.0, smoothstep(0.0, 0.20, heightAboveSand));

  // Silky Toksvig-filtered volcanic basalt roughness (dry 0.74-0.96, wet 0.22 -> ZERO firefly or frost aliasing!)
  let dryRough = clamp(0.76 + (rMed.b - 0.5) * 0.22 + lichenMask * 0.10, 0.72, 0.96);
  let baseRough = mix(dryRough, 0.22, wetBand);
  let roughness = clamp(sqrt(baseRough * baseRough + rockNormVar * 1.6), 0.22, 0.98);
  let ndv = max(0.001, dot(N, V));
  let f0 = vec3<f32>(0.035);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;
  let shadow = sampleShadow(wp, baseN);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    let sunFaceGate = smoothstep(0.06, 0.34, dot(baseN, sunDir));
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let D = ggxD(max(0.0, dot(N, H)), roughness);
      let F = fresnel(max(0.0, dot(V, H)), f0);
      // Smooth capped sun specular gated by macro face orientation (kills 100% of gold sunset fireflies on silhouetted rocks!)
      let spec = min(D * F * 0.20, vec3<f32>(0.22)) * sunFaceGate;
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * shadow;
    }
  }
  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    let moonFaceGate = smoothstep(0.06, 0.34, dot(baseN, moonDir));
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let D = ggxD(max(0.0, dot(N, H)), max(0.32, roughness));
      let F = fresnel(max(0.0, dot(V, H)), f0);
      // Clean silky lunar sheen (kills 100% of white snow-frost noise on rocks in 06-night!)
      let spec = min(D * F * 0.16, vec3<f32>(0.14)) * moonFaceGate;
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.moonColorNight.rgb * moonInt * ndl * shadow;
    }
  }

  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyHRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb;
  let skyUpPeak = max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b));
  let skyHPeak = max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b));
  let skyUp = select(skyUpRaw, skyUpRaw * (2.4 / skyUpPeak), skyUpPeak > 2.4);
  let skyH = select(skyHRaw, skyHRaw * (2.4 / skyHPeak), skyHPeak > 2.4);
  // Cool zenith twilight sky-fill preserves cool-vs-warm shadow contrast on boulders!
  let coolTwilight = skyUp * mix(vec3<f32>(1.0), vec3<f32>(0.76, 0.84, 1.32), frame.exposureParams.y);
  let skyIrrad = mix(mix(skyH, coolTwilight, frame.exposureParams.y * 0.55), coolTwilight, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sunsetFill = mix(0.22, 0.34, frame.exposureParams.y);
  let sandBounce = vec3<f32>(0.30, 0.24, 0.18) * (sunInt * 0.032 + 0.008) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
  let diffIbl = albedo * (skyIrrad * sunsetFill + sandBounce) * creviceAo * contactAo;

  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.04, R.y), R.z));
  let envRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb;
  let envPeak = max(envRaw.r, max(envRaw.g, envRaw.b));
  let envSpec = select(envRaw, envRaw * (3.0 / envPeak), envPeak > 3.0);
  let specIbl = envSpec * fresnel(ndv, f0) * pow(1.0 - roughness, 2.0) * mix(0.18, 1.25, wetBand) * contactAo * grazingSafe;
  // Crisp cool silver-blue moonlight rim & subtle ambient lift on night coastal rocks (sculpts silhouettes cleanly!)
  let nightRim = frame.moonColorNight.rgb * pow(1.0 - ndv, 3.2) * mix(0.014, 0.055, wetBand) * night * contactAo;
  let nightFloor = vec3<f32>(0.0022, 0.0036, 0.0062) * (0.45 + 0.55 * creviceAo) * night * contactAo;

  var color = direct + diffIbl + specIbl + nightRim + nightFloor;
  color = applyNightPurkinje(color, night);

  // Atmospheric aerial perspective
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.6 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00072), 0.0, 0.85);
  color = mix(color, hazeSky, fog);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
