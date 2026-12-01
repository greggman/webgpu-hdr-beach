// Resolves 4x MSAA depth32float into a single-sample r32float texture so the
// ocean surface shader can compute exact water-column depth for Beer-Lambert
// turquoise absorption, refraction clamping, and boulder/shoreline foam.

@group(0) @binding(0) var msaaDepthTex: texture_depth_multisampled_2d;

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
  let coord = vec2<i32>(pos.xy);
  let d0 = textureLoad(msaaDepthTex, coord, 0);
  let d1 = textureLoad(msaaDepthTex, coord, 1);
  let d2 = textureLoad(msaaDepthTex, coord, 2);
  let d3 = textureLoad(msaaDepthTex, coord, 3);
  return min(min(d0, d1), min(d2, d3));
}
