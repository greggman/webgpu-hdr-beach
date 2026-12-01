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
@group(0) @binding(1) var hdrSceneTex: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  var out: VsOut;
  out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  out.uv = vec2<f32>(x, y);
  return out;
}

// High-frequency interleaved gradient noise for 8-bit SDR dithering
fn interleavedGradientNoise(pixel: vec2<f32>) -> f32 {
  let magic = vec3<f32>(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(dot(pixel, magic.xy)));
}

// Standard sRGB OETF (linear -> sRGB) for non-negative values
fn srgbOetfScalar(c: f32) -> f32 {
  if (c <= 0.0031308) {
    return c * 12.92;
  }
  return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn linearToSrgb(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    srgbOetfScalar(max(c.r, 0.0)),
    srgbOetfScalar(max(c.g, 0.0)),
    srgbOetfScalar(max(c.b, 0.0))
  );
}

// Extended sRGB OETF for rgba16float HDR swapchain (colorSpace: 'srgb', mode: 'extended')
fn linearToExtendedSrgb(c: vec3<f32>) -> vec3<f32> {
  let s = sign(c);
  let a = abs(c);
  return s * vec3<f32>(
    srgbOetfScalar(a.r),
    srgbOetfScalar(a.g),
    srgbOetfScalar(a.b)
  );
}

// AgX Filmic Tonemapping (Troy Sobotka / Benjamin Wrensch polynomial fit)
fn agxDefaultContrastApprox(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2
    - 40.14 * x4 * x
    + 31.96 * x4
    - 6.868 * x2 * x
    + 0.4298 * x2
    + 0.1191 * x
    - 0.00232;
}

fn agxTonemapSdr(color: vec3<f32>) -> vec3<f32> {
  // Rec.709 linear -> AgX inset matrix (column-major in WGSL)
  let agxMat = mat3x3<f32>(
    vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
    vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
    vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
  );
  let agxOutMat = mat3x3<f32>(
    vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
    vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
    vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)
  );

  var val = agxMat * max(color, vec3<f32>(0.0));
  let minEv = -12.47393;
  let maxEv = 4.026069;
  val = clamp(log2(max(val, vec3<f32>(1e-6))), vec3<f32>(minEv), vec3<f32>(maxEv));
  val = (val - minEv) / (maxEv - minEv);
  val = agxDefaultContrastApprox(val);
  val = agxOutMat * val;

  // Subtle tropical punchy look (slight contrast & vividness)
  let luma = dot(val, vec3<f32>(0.2126, 0.7152, 0.0722));
  val = max(vec3<f32>(0.0), mix(vec3<f32>(luma), val, 1.08));
  return clamp(val, vec3<f32>(0.0), vec3<f32>(1.0));
}

// HDR-preserving filmic rolloff: keeps midtones consistent with SDR while
// letting intense HDR sun, specular glints, and bloom extend up to peakWhite.
fn hdrFilmicMap(color: vec3<f32>, peakWhite: f32) -> vec3<f32> {
  let c = max(color, vec3<f32>(0.0));
  // Subtle AgX inset desaturation only on extreme highlights (> 1.0) so bright
  // orange sunsets shift cleanly toward blazing warm gold/white.
  let agxInset = mat3x3<f32>(
    vec3<f32>(0.88, 0.06, 0.06),
    vec3<f32>(0.06, 0.88, 0.06),
    vec3<f32>(0.06, 0.06, 0.88)
  );
  let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let hiBlend = smoothstep(0.85, 6.0, lum);
  let insetC = mix(c, agxInset * c, hiBlend * 0.55);

  // Soft shoulder in linear space: identity below knee=0.85, asymptotic to peakWhite
  let knee = 0.85;
  let head = max(0.5, peakWhite - knee);
  let mapped = select(
    insetC,
    vec3<f32>(knee) + head * tanh((insetC - vec3<f32>(knee)) / head),
    insetC > vec3<f32>(knee)
  );

  // Slight contrast toe for rich shadows
  let toe = mapped * mapped / (mapped * mapped + vec3<f32>(0.0025));
  return mix(mapped, mapped * toe, 0.35);
}

@fragment
fn fs_present_sdr(in: VsOut) -> @location(0) vec4<f32> {
  let hdr = textureSampleLevel(hdrSceneTex, linearSampler, in.uv, 0.0).rgb;
  let exposed = hdr * frame.exposureParams.x;
  let agxOut = agxTonemapSdr(exposed);
  // AgX curve already outputs near-display sRGB-encoded values; blend gentle
  // triangular blue-noise/IGN dither to prevent 8-bit sky banding.
  let n1 = interleavedGradientNoise(in.pos.xy);
  let n2 = interleavedGradientNoise(in.pos.xy + vec2<f32>(17.0, 31.0));
  let dither = (n1 + n2 - 1.0) / 255.0;
  let finalRgb = clamp(agxOut + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(finalRgb, 1.0);
}

@fragment
fn fs_present_hdr(in: VsOut) -> @location(0) vec4<f32> {
  let hdr = textureSampleLevel(hdrSceneTex, linearSampler, in.uv, 0.0).rgb;
  let exposed = hdr * frame.exposureParams.x;
  // Target 6.0x SDR reference white peak (e.g. ~600-1200 nits on XDR displays)
  let hdrLinear = hdrFilmicMap(exposed, 6.0);
  // Encode with extended sRGB OETF matching canvas colorSpace: 'srgb', mode: 'extended'
  let encoded = linearToExtendedSrgb(hdrLinear);
  return vec4<f32>(encoded, 1.0);
}
