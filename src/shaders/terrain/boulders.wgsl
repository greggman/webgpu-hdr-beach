// Instanced Procedural Coastal Granite / Volcanic Basalt Boulders Shader
// Triplanar stratified rock, dark glossy intertidal wet waterline, subtle
// tropical moss above high tide, 2-cascade shadows, and aerial perspective.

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
  var w = pow(abs(n), vec3<f32>(4.0));
  w /= max(0.001, w.x + w.y + w.z);
  let sx = textureSample(rockPbrTex, repeatSampler, wp.zy * scale);
  let sy = textureSample(rockPbrTex, repeatSampler, wp.xz * scale);
  let sz = textureSample(rockPbrTex, repeatSampler, wp.xy * scale);
  return sx * w.x + sy * w.y + sz * w.z;
}

fn sampleShadow(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
  let clip = frame.shadowViewProj0 * vec4<f32>(wp + wn * 0.07, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  let texel = 1.4 / 2048.0;
  var s = 0.0;
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, 0, ndc.z - frame.terrainBounds.w);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(texel, 0.0), 0, ndc.z - frame.terrainBounds.w);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(texel, 0.0), 0, ndc.z - frame.terrainBounds.w);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv + vec2<f32>(0.0, texel), 0, ndc.z - frame.terrainBounds.w);
  s += textureSampleCompareLevel(shadowMapArray, shadowSampler, uv - vec2<f32>(0.0, texel), 0, ndc.z - frame.terrainBounds.w);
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

  let rDetail = sampleRockTriplanar(wp, baseN, 0.36);
  let rMacro = sampleRockTriplanar(wp, baseN, 0.09);

  // Warm sun-bleached coastal granite / weathered volcanic rock palette (Seychelles + Maui)
  let darkRock = mix(vec3<f32>(0.09, 0.085, 0.082), vec3<f32>(0.13, 0.115, 0.105), in.tint);
  let lightRock = mix(vec3<f32>(0.34, 0.30, 0.26), vec3<f32>(0.42, 0.37, 0.31), in.tint);
  var albedo = mix(darkRock, lightRock, rDetail.r * 0.55 + rMacro.r * 0.45);
  albedo *= 0.58 + 0.42 * rDetail.g;

  // Subtle sun-warmed coastal lichen / moss nestled on upper flat crevices above tide
  let mossMask = smoothstep(0.45, 0.85, baseN.y) * smoothstep(1.2, 2.5, wp.y) * smoothstep(0.42, 0.78, rDetail.a);
  albedo = mix(albedo, vec3<f32>(0.085, 0.155, 0.042), mossMask * 0.48);

  // Dark glossy wet intertidal splash band near sea level
  let wetBand = 1.0 - smoothstep(0.15, 1.05 + rMacro.r * 0.35, wp.y);
  albedo *= mix(1.0, 0.38, wetBand);

  // Dusting of white coral sand settled in upward-facing hollows near beach level
  let sandDust = smoothstep(0.55, 0.92, baseN.y) * (1.0 - smoothstep(0.4, 2.2, wp.y)) * (1.0 - wetBand) * 0.35;
  albedo = mix(albedo, vec3<f32>(0.80, 0.75, 0.65), sandDust);

  let roughness = mix(clamp(rDetail.b, 0.42, 0.92), 0.11, wetBand);
  let N = normalize(baseN + vec3<f32>((rDetail.r - 0.5) * 0.35, 0.0, (rMacro.r - 0.5) * 0.25));
  let ndv = max(0.001, dot(N, V));
  let f0 = vec3<f32>(0.04);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let shadow = sampleShadow(wp, baseN);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let ndl = max(0.0, dot(N, sunDir));
    if (ndl > 0.0) {
      let H = normalize(V + sunDir);
      let D = ggxD(max(0.0, dot(N, H)), max(0.06, roughness));
      let F = fresnel(max(0.0, dot(V, H)), f0);
      let spec = D * F * 0.25;
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + spec) * frame.sunColorInt.rgb * sunInt * ndl * shadow;
    }
  }
  if (moonInt > 0.001) {
    let ndl = max(0.0, dot(N, moonDir));
    if (ndl > 0.0) {
      let H = normalize(V + moonDir);
      let D = ggxD(max(0.0, dot(N, H)), max(0.08, roughness));
      let F = fresnel(max(0.0, dot(V, H)), f0);
      direct += ((vec3<f32>(1.0) - F) * albedo / PI + D * F * 0.22) * frame.moonColorNight.rgb * moonInt * ndl * shadow;
    }
  }

  let skyUp = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyH = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.12, N.z))), 0.0).rgb;
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.42, 0.37, 0.30) * (sunInt * 0.06 + 0.01) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
  let ao = 0.52 + 0.48 * rDetail.g;
  let diffIbl = albedo * (skyIrrad * 0.40 + sandBounce) * ao;

  let R = reflect(-V, N);
  let reflDir = normalize(vec3<f32>(R.x, max(0.02, R.y), R.z));
  let envSpec = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(reflDir), 0.0).rgb;
  let specIbl = envSpec * fresnel(ndv, f0) * pow(1.0 - roughness, 1.8) * mix(0.45, 1.15, wetBand);

  var color = direct + diffIbl + specIbl;

  // Atmospheric aerial perspective
  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.6 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00075), 0.0, 0.85);
  color = mix(color, hazeSky, fog);

  if (in.clipPlane < 0.0) {
    discard;
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
