// Depth-Only Shadow Map Shaders for Coconut Palms (Trunks + Alpha-Tested Fronds)
// and Tropical Flowers/Foliage so genuine dappled palm-frond shadows sway
// cleanly across the white coral sand beach.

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

struct ShadowCascade {
  index: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> cascade: ShadowCascade;
@group(0) @binding(2) var clampSampler: sampler;
@group(0) @binding(3) var palmFrondAlbedoTex: texture_2d<f32>;

struct PalmVsIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) params: vec4<f32>,
};

struct FrondShadowVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

fn applyPalmWind(pos: vec3<f32>, windWeight: f32, phase: f32, isFrond: bool) -> vec3<f32> {
  let t = frame.cameraPosTime.w;
  let windDir = frame.windParams.xy;
  let slowSway = sin(t * 0.85 + phase) * 0.24 + sin(t * 1.45 + phase * 1.7) * 0.08;
  var offset = vec3<f32>(windDir.x * slowSway, 0.0, windDir.y * slowSway) * windWeight;
  if (isFrond) {
    let tipFlutter = sin(t * 2.8 + phase * 2.1 + pos.x * 0.5) * 0.11 * max(0.0, windWeight - 0.6);
    offset += vec3<f32>(windDir.x * tipFlutter, tipFlutter * 0.65, windDir.y * tipFlutter);
  }
  return pos + offset;
}

@vertex
fn vs_palm_wood_shadow(in: PalmVsIn) -> @builtin(position) vec4<f32> {
  let wp = applyPalmWind(in.pos, in.params.x, in.params.y, false);
  var vp = frame.shadowViewProj0;
  if (cascade.index == 1u) {
    vp = frame.shadowViewProj1;
  }
  return vp * vec4<f32>(wp, 1.0);
}

@vertex
fn vs_palm_frond_shadow(in: PalmVsIn) -> FrondShadowVsOut {
  let wp = applyPalmWind(in.pos, in.params.x, in.params.y, true);
  var vp = frame.shadowViewProj0;
  if (cascade.index == 1u) {
    vp = frame.shadowViewProj1;
  }
  var out: FrondShadowVsOut;
  out.pos = vp * vec4<f32>(wp, 1.0);
  out.uv = in.uv;
  return out;
}

@fragment
fn fs_palm_frond_shadow(in: FrondShadowVsOut) {
  let alpha = textureSample(palmFrondAlbedoTex, clampSampler, in.uv).a;
  if (alpha < 0.42) {
    discard;
  }
}

struct FlowerVsIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) colorSss: vec4<f32>,
  @location(3) params: vec4<f32>,
};

@vertex
fn vs_flower_shadow(in: FlowerVsIn) -> @builtin(position) vec4<f32> {
  let t = frame.cameraPosTime.w;
  let wDir = frame.windParams.xy;
  let sway = (sin(t * 2.1 + in.params.z) * 0.08 + sin(t * 3.7 + in.params.z * 1.6) * 0.035) * in.params.y;
  let wp = in.pos + vec3<f32>(wDir.x * sway, sway * 0.25, wDir.y * sway);
  var vp = frame.shadowViewProj0;
  if (cascade.index == 1u) {
    vp = frame.shadowViewProj1;
  }
  return vp * vec4<f32>(wp, 1.0);
}
