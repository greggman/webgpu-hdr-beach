// Tropical Flowers (Hibiscus, Plumeria, Bird-of-Paradise) & Coastal Foliage Shader
// Features velvety petal subsurface translucency, glossy tropical leaf sheen,
// gentle breeze flutter, CSM shadows, sky IBL, and aerial perspective.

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
  @location(3) params: vec4<f32>, // x=roughness, y=windWeight, z=windPhase, w=sheen
};

struct FlowerVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) colorSss: vec4<f32>,
  @location(3) params: vec4<f32>,
  @location(4) clipPlane: f32,
};

fn buildFlowerVs(in: FlowerVsIn, useRefl: bool) -> FlowerVsOut {
  let t = frame.cameraPosTime.w;
  let wDir = frame.windParams.xy;
  let sway = (sin(t * 2.1 + in.params.z) * 0.08 + sin(t * 3.7 + in.params.z * 1.6) * 0.035) * in.params.y;
  let wp = in.pos + vec3<f32>(wDir.x * sway, sway * 0.25, wDir.y * sway);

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

fn sampleShadow(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
  let clip = frame.shadowViewProj0 * vec4<f32>(wp + wn * 0.04, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  return textureSampleCompareLevel(shadowMapArray, shadowSampler, uv, 0, ndc.z - frame.terrainBounds.w);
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
  let N = normalize(select(-in.worldNormal, in.worldNormal, isFront));

  // Subtle organic botanical vein micro-texture variation
  let vein = 0.93 + 0.07 * sin(wp.x * 65.0 + wp.z * 52.0 + wp.y * 80.0);
  let albedo = in.colorSss.rgb * vein;
  let sssWeight = in.colorSss.a;
  let roughness = in.params.x;
  let sheen = in.params.w;

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunInt = frame.sunColorInt.w;
  let moonInt = frame.moonDirInt.w;
  let shadow = sampleShadow(wp, N);

  var direct = vec3<f32>(0.0);
  if (sunInt > 0.001) {
    let rawNdl = dot(N, sunDir);
    let wrapNdl = clamp((rawNdl + 0.30) / 1.30, 0.0, 1.0);
    let H = normalize(V + sunDir);
    let specPower = mix(18.0, 72.0, 1.0 - roughness);
    let spec = pow(max(0.0, dot(N, H)), specPower) * sheen * 0.42 * max(0.0, rawNdl);

    // Translucent sunlit glow through tropical petals & leaves!
    let backDir = normalize(sunDir + N * 0.28);
    let backGlow = pow(clamp(dot(V, -backDir), 0.0, 1.0), 2.8);
    let sss = albedo * 1.45 * (backGlow * 0.95 + max(0.0, -rawNdl) * 0.35) * sssWeight;

    let effShadow = mix(0.28, 1.0, shadow);
    direct += ((albedo / PI) * wrapNdl + vec3<f32>(spec) + sss) * frame.sunColorInt.rgb * sunInt * effShadow;
  }

  if (moonInt > 0.001) {
    let wrapNdl = clamp((dot(N, moonDir) + 0.35) / 1.35, 0.0, 1.0);
    direct += (albedo / PI) * frame.moonColorNight.rgb * moonInt * wrapNdl;
  }

  let skyUp = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
  let skyH = textureSampleLevel(skyReflLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(N.x, 0.15, N.z))), 0.0).rgb;
  let skyIrrad = mix(skyH, skyUp, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let sandBounce = vec3<f32>(0.45, 0.41, 0.34) * (sunInt * 0.08 + 0.01) * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
  var color = direct + albedo * (skyIrrad * 0.48 + sandBounce);

  // Velvety/glossy grazing Fresnel rim on petals & waxy tropical foliage
  let ndv = max(0.001, dot(N, V));
  let fres = pow(1.0 - ndv, 3.8) * sheen * 0.35;
  color += skyUp * fres;

  let viewDir = normalize(wp - frame.cameraPosTime.xyz);
  let hazeSky = textureSampleLevel(skyViewLut, clampSampler, dirToSkyUv(normalize(vec3<f32>(viewDir.x, max(0.025, viewDir.y * 0.5 + 0.03), viewDir.z))), 0.0).rgb;
  let fog = clamp(1.0 - exp(-camDist * 0.00072), 0.0, 0.85);
  color = mix(color, hazeSky, fog);

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
