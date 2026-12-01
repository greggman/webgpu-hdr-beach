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

  // 4-Scale triplanar volcanic basalt detail including close-up 8.5x vesicular basalt micro-grain
  // (transforms 15-25cm foreground pebbles in 07-closeup & 03-noon into razor-crisp porous volcanic rock!)
  let rMacro = sampleRockTriplanar(wp, baseN, 0.22);
  let rMed = sampleRockTriplanar(wp, baseN, 0.68);
  let rMicro = sampleRockTriplanar(wp, baseN, 2.2);
  let rFine = sampleRockTriplanar(wp, baseN, 11.0);
  let fineWeight = 1.0 - smoothstep(2.5, 16.0, camDist);

  let bumpH = rMacro.r * 0.34 + rMed.r * 0.28 + rMicro.r * 0.18 + rFine.r * (0.20 + 0.26 * fineWeight);
  let dHdx = dpdx(bumpH);
  let dHdy = dpdy(bumpH);
  let dPdx = dpdx(wp);
  let dPdy = dpdy(wp);
  let r1 = cross(dPdy, baseN);
  let r2 = cross(baseN, dPdx);
  let det = dot(dPdx, r1);
  let ndvBase = max(0.0, dot(baseN, V));
  var surfGrad = vec3<f32>(0.0);
  if (abs(det) > 1e-4) {
    surfGrad = clamp((r1 * dHdx + r2 * dHdy) / det, vec3<f32>(-1.55), vec3<f32>(1.55));
  }
  let grazingSafe = smoothstep(0.16, 0.52, ndvBase);
  let bumpScale = mix(0.38, 0.78, fineWeight) * grazingSafe * (1.0 - smoothstep(28.0, 125.0, camDist));
  let N = normalize(baseN - surfGrad * bumpScale);

  // Toksvig screen-space normal variance kills ALL 1px TV-static specular pinprick fireflies on wet dark basalt!
  let dNdx = dpdx(N);
  let dNdy = dpdy(N);
  let rockNormVar = clamp(dot(dNdx, dNdx) + dot(dNdy, dNdy), 0.0, 0.65);

  // 3-Zone Tropical Volcanic Basalt (charcoal cleavage facets + warm ochre iron-oxide staining + porous micro-pitting!)
  let darkBasalt = mix(vec3<f32>(0.020, 0.020, 0.024), vec3<f32>(0.042, 0.036, 0.030), in.tint);
  let slateFace = mix(vec3<f32>(0.072, 0.078, 0.086), vec3<f32>(0.140, 0.126, 0.112), in.tint);
  var albedo = mix(darkBasalt, slateFace, rMacro.r * 0.28 + rMed.r * 0.28 + rMicro.r * 0.22 + rFine.r * 0.22);

  // Warm iron-oxide rust / volcanic ochre mineral veining inside fractured joints & crevices!
  let ironStain = (1.0 - smoothstep(0.18, 0.56, rMacro.g)) * smoothstep(0.35, 0.85, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.19, 0.105, 0.052), ironStain * 0.58);

  // Crisp fractured crevice occlusion & close-up vesicular volcanic basalt pores
  let creviceAo = mix(0.18, 1.0, rMacro.g * 0.36 + rMed.g * 0.30 + rFine.g * 0.34);
  albedo *= creviceAo;

  // Zone 3: Salt-weathered pale sunlit upper rock cap + coastal golden-sage lichen
  let capMask = smoothstep(0.54, 0.88, baseN.y) * smoothstep(0.85, 1.9, wp.y);
  albedo = mix(albedo, vec3<f32>(0.24, 0.22, 0.195), capMask * smoothstep(0.35, 0.82, rMacro.r) * 0.48);
  let lichenMask = capMask * smoothstep(0.52, 0.84, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.105, 0.128, 0.055), lichenMask * 0.48);

  // Zone 2: Olive-emerald sea-algae & pale intertidal barnacle band (0.28..0.88m)
  let algaeBand = exp(-pow((wp.y - 0.54) / 0.26, 2.0)) * smoothstep(0.26, 0.72, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.022, 0.075, 0.024), algaeBand * 0.72);
  let barnacleSpeck = exp(-pow((wp.y - 0.36) / 0.16, 2.0)) * smoothstep(0.72, 0.90, rMicro.r);
  albedo = mix(albedo, vec3<f32>(0.36, 0.35, 0.31), barnacleSpeck * 0.42);

  // Zone 1: Glossy jet-black wet volcanic intertidal collar (0.0..0.85m above sea level — unmistakable ocean spray sheen!)
  let wetBand = 1.0 - smoothstep(0.14, 0.86 + rMacro.r * 0.26, wp.y);
  albedo *= mix(1.0, 0.24, wetBand);

  // Tight coral-sand drift micro-skirt strictly along bottom 0..4cm contact seam
  // (NEVER paints over the tops of small 15-25cm foreground basalt cobbles in 07-flowers-closeup!)
  let terrainUv = clamp((wp.xz - frame.terrainBounds.xy) * frame.terrainBounds.z, vec2<f32>(0.001), vec2<f32>(0.999));
  let groundY = textureSampleLevel(heightfieldTex, clampSampler, terrainUv, 0.0).r;
  let heightAboveSand = max(0.0, wp.y - groundY);
  let sandApron = (1.0 - smoothstep(0.0, 0.036 + rMicro.r * 0.022, heightAboveSand)) * smoothstep(0.0, 0.55, 1.0 - baseN.y) * (1.0 - wetBand * 0.85);
  albedo = mix(albedo, vec3<f32>(0.42, 0.37, 0.31), sandApron * 0.62);
  let contactAo = mix(0.34, 1.0, smoothstep(0.0, 0.22, heightAboveSand));

  // Crisp dry volcanic basalt (0.74-0.95) vs silky Toksvig-filtered wet intertidal rock (0.16 -> ZERO white pinprick noise!)
  let dryRough = clamp(0.76 + (rMed.b - 0.5) * 0.26 + lichenMask * 0.10, 0.68, 0.96);
  let baseRough = mix(dryRough, 0.16, wetBand);
  let roughness = clamp(sqrt(baseRough * baseRough + rockNormVar * 1.45), 0.16, 0.98);
  let ndv = max(0.001, dot(N, V));
  let f0 = vec3<f32>(0.038);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let night = frame.moonColorNight.w;
  let shadow = sampleShadow(wp, baseN);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let D = ggxD(max(0.0, dot(N, H)), roughness);
      let F = fresnel(max(0.0, dot(V, H)), f0);
      let spec = min(D * F * 0.24, vec3<f32>(0.85));
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * shadow;
    }
  }
  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let D = ggxD(max(0.0, dot(N, H)), roughness);
      let F = fresnel(max(0.0, dot(V, H)), f0);
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + min(D * F * 0.26, vec3<f32>(0.55))) * frame.moonColorNight.rgb * moonInt * ndl * shadow;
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
