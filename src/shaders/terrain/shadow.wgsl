// Depth-only 2-Cascade Directional Shadow Map Vertex Shaders (Terrain & Boulders)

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
@group(0) @binding(3) var heightfieldTex: texture_2d<f32>;

@vertex
fn vs_terrain_shadow(@location(0) xz: vec2<f32>) -> @builtin(position) vec4<f32> {
  let uv = clamp((xz - frame.terrainBounds.xy) * frame.terrainBounds.z, vec2<f32>(0.001), vec2<f32>(0.999));
  let h = textureSampleLevel(heightfieldTex, clampSampler, uv, 0.0).r;
  var vp = frame.shadowViewProj0;
  if (cascade.index == 1u) {
    vp = frame.shadowViewProj1;
  }
  return vp * vec4<f32>(xz.x, h, xz.y, 1.0);
}

struct BoulderVsIn {
  @location(0) localPos: vec3<f32>,
  @location(1) localNormal: vec3<f32>,
  @location(2) instPosYaw: vec4<f32>,
  @location(3) instScaleTint: vec4<f32>,
};

fn rotateY(v: vec3<f32>, angle: f32) -> vec3<f32> {
  let c = cos(angle);
  let s = sin(angle);
  return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

@vertex
fn vs_boulder_shadow(in: BoulderVsIn) -> @builtin(position) vec4<f32> {
  let scaled = in.localPos * in.instScaleTint.xyz;
  let wp = rotateY(scaled, in.instPosYaw.w) + in.instPosYaw.xyz;
  var vp = frame.shadowViewProj0;
  if (cascade.index == 1u) {
    vp = frame.shadowViewProj1;
  }
  return vp * vec4<f32>(wp, 1.0);
}
