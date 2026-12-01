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

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  var out: VsOut;
  let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
  out.pos = vec4<f32>(ndc, 0.9999, 1.0);
  out.ndc = ndc;
  return out;
}

@fragment
fn fs_sky_bootstrap(in: VsOut) -> @location(0) vec4<f32> {
  let clip = vec4<f32>(in.ndc, 1.0, 1.0);
  let worldH = frame.invViewProj * clip;
  let worldPos = worldH.xyz / worldH.w;
  let dir = normalize(worldPos - frame.cameraPosTime.xyz);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let sunUp = smoothstep(-0.08, 0.25, sunDir.y);
  let night = frame.moonColorNight.w;

  let horizon = pow(1.0 - clamp(abs(dir.y), 0.0, 1.0), 4.0);
  let dayZenith = vec3<f32>(0.10, 0.34, 0.85);
  let dayHorizon = vec3<f32>(0.55, 0.78, 0.98);
  let sunsetHorizon = vec3<f32>(1.45, 0.48, 0.16);
  let nightZenith = vec3<f32>(0.004, 0.008, 0.022);
  let nightHorizon = vec3<f32>(0.015, 0.025, 0.055);

  let golden = frame.exposureParams.y;
  var sky = mix(dayZenith, dayHorizon, horizon);
  sky = mix(sky, sunsetHorizon, golden * horizon * 0.85);
  sky = mix(sky * max(0.06, sunUp), mix(nightZenith, nightHorizon, horizon), night);

  // HDR Sun disc + aureole
  let sunCos = dot(dir, sunDir);
  let sunVis = smoothstep(-0.02, 0.05, sunDir.y) * smoothstep(-0.02, 0.02, dir.y);
  let sunDisc = smoothstep(0.99975, 0.99993, sunCos) * 48.0 * sunVis;
  let sunGlow = pow(max(sunCos, 0.0), 96.0) * 3.5 * sunVis;
  sky += frame.sunColorInt.rgb * (sunDisc + sunGlow);

  // HDR Moon disc at night
  let moonCos = dot(dir, moonDir);
  let moonVis = night * smoothstep(-0.02, 0.05, moonDir.y) * smoothstep(-0.02, 0.02, dir.y);
  let moonDisc = smoothstep(0.99972, 0.99990, moonCos) * 3.2 * moonVis;
  let moonGlow = pow(max(moonCos, 0.0), 128.0) * 0.35 * moonVis;
  sky += frame.moonColorNight.rgb * (moonDisc + moonGlow);

  return vec4<f32>(sky, 1.0);
}
