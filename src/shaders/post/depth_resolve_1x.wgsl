// Copies single-sample depth32float (mobile single-sample path) into an r32float
// texture so the ocean shader and sun shafts share one uniform depth interface.

@group(0) @binding(0) var depthTex1x: texture_depth_2d;

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
  return textureLoad(depthTex1x, vec2<i32>(pos.xy), 0);
}
