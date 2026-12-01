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
  let texel = 1.4 / 2048.0;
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

  // Smooth multi-scale triplanar granite/basalt detail with safe micro-relief
  let rMacro = sampleRockTriplanar(wp, baseN, 0.22);
  let rMed = sampleRockTriplanar(wp, baseN, 0.68);
  let rMicro = sampleRockTriplanar(wp, baseN, 2.2);

  let bumpH = rMacro.r * 0.45 + rMed.r * 0.35 + rMicro.r * 0.20;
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
    surfGrad = clamp((r1 * dHdx + r2 * dHdy) / det, vec3<f32>(-1.1), vec3<f32>(1.1));
  }
  let grazingSafe = smoothstep(0.18, 0.55, ndvBase);
  let bumpScale = 0.16 * grazingSafe * (1.0 - smoothstep(28.0, 110.0, camDist));
  let N = normalize(baseN - surfGrad * bumpScale);

  // Authentic dark Hawaiian/Tahitian volcanic charcoal-basalt (#292624 -> #524b44, NOT pale quarry concrete!)
  let darkBasalt = mix(vec3<f32>(0.024, 0.022, 0.022), vec3<f32>(0.042, 0.038, 0.034), in.tint);
  let lightBasalt = mix(vec3<f32>(0.105, 0.098, 0.090), vec3<f32>(0.165, 0.148, 0.130), in.tint);
  var albedo = mix(darkBasalt, lightBasalt, rMacro.r * 0.38 + rMed.r * 0.36 + rMicro.r * 0.26);

  // Deepen fracture crevices & crystalline basalt mineral pits
  let creviceAo = mix(0.24, 1.0, rMacro.g * 0.55 + rMed.g * 0.45);
  albedo *= creviceAo;

  // Weathered coastal lichen / golden-sage salt patina on sunlit dry upper faces
  let lichenMask =
    smoothstep(0.45, 0.85, baseN.y) *
    smoothstep(0.95, 2.2, wp.y) *
    smoothstep(0.50, 0.82, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.095, 0.115, 0.058), lichenMask * 0.45);

  // Olive-green mossy sea-algae splash band (0.30..0.85m above sea level)
  let algaeBand = exp(-pow((wp.y - 0.52) / 0.24, 2.0)) * smoothstep(0.32, 0.76, rMed.a);
  albedo = mix(albedo, vec3<f32>(0.024, 0.068, 0.022), algaeBand * 0.62);

  // Stark dark glossy wet black volcanic tidal collar (0.0..0.52m above water!)
  let wetBand = 1.0 - smoothstep(0.06, 0.52 + rMacro.r * 0.20, wp.y);
  albedo *= mix(1.0, 0.34, wetBand);

  // Fine coral-sand drift nestled organically at rock base & upward crevices + dark contact AO
  let terrainUv = clamp((wp.xz - frame.terrainBounds.xy) * frame.terrainBounds.z, vec2<f32>(0.001), vec2<f32>(0.999));
  let groundY = textureSampleLevel(heightfieldTex, clampSampler, terrainUv, 0.0).r;
  let heightAboveSand = max(0.0, wp.y - groundY);
  let sandGroundMask = (1.0 - smoothstep(0.02, 0.20, heightAboveSand)) * smoothstep(0.28, 0.72, baseN.y) * (1.0 - wetBand);
  albedo = mix(albedo, vec3<f32>(0.48, 0.43, 0.36), sandGroundMask * 0.55);
  let contactAo = mix(0.38, 1.0, smoothstep(0.0, 0.32, heightAboveSand));

  // Matte dry basalt (0.78-0.96) vs glossy wet-black tidal collar (0.11)
  let dryRough = clamp(0.80 + (rMed.b - 0.5) * 0.24 + lichenMask * 0.10, 0.72, 0.96);
  let roughness = mix(dryRough, 0.11, wetBand);
  let ndv = max(0.001, dot(N, V));
  let f0 = vec3<f32>(0.036);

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
      let spec = D * F * 0.20;
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * shadow;
    }
  }
  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let D = ggxD(max(0.0, dot(N, H)), roughness);
      let F = fresnel(max(0.0, dot(V, H)), f0);
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + D * F * 0.16) * frame.moonColorNight.rgb * moonInt * ndl * shadow;
    }
  }

  let skyUpRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyHRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb;
  let skyUpPeak = max(skyUpRaw.r, max(skyUpRaw.g, skyUpRaw.b));
  let skyHPeak = max(skyHRaw.r, max(skyHRaw.g, skyHRaw.b));
  let skyUp = select(skyUpRaw, skyUpRaw * (2.4 / skyUpPeak), skyUpPeak > 2.4);
  let skyH = select(skyHRaw, skyHRaw * (2.4 / skyHPeak), skyHPeak > 2.4);
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  // Subtle warm ocean/sky fill during golden hour/sunset preserves sculptural basalt facet relief
  // instead of crushing foreground rocks into featureless black!
  let sunsetFill = mix(0.22, 0.38, frame.exposureParams.y);
  let sandBounce = vec3<f32>(0.30, 0.24, 0.18) * (sunInt * 0.036 + 0.008) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
  let diffIbl = albedo * (skyIrrad * sunsetFill + sandBounce) * creviceAo * contactAo;

  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.04, R.y), R.z));
  let envRaw = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb;
  let envPeak = max(envRaw.r, max(envRaw.g, envRaw.b));
  let envSpec = select(envRaw, envRaw * (3.0 / envPeak), envPeak > 3.0);
  // Smooth grazing attenuation prevents artificial bright metallic edge bleed on lower rock silhouettes!
  let specIbl = envSpec * fresnel(ndv, f0) * pow(1.0 - roughness, 2.4) * mix(0.14, 0.72, wetBand) * contactAo * grazingSafe;

  var color = direct + diffIbl + specIbl;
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
