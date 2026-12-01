// 100% GPU Compute Dual-Component 256x256 Spectral Ocean FFT (Tessendorf / JONSWAP)
//
// Pipeline:
//   Startup:
//     1. cs_init_h0          -> generates initial complex spectrum h0(k) & h0*(-k)
//   Per-frame:
//     2. cs_time_spectrum    -> evolves dispersion omega(k)*t into two complex fields:
//                               .xy = h(k,t) (vertical height)
//                               .zw = i*(kx/|k|)*h(k,t) + i*(i*(kz/|k|)*h(k,t))
//                                   = combined Dx + i*Dz horizontal chop!
//     3. cs_fft_horizontal   -> 256-point workgroup shared-memory radix-2 IFFT (rows)
//     4. cs_fft_vertical     -> 256-point workgroup shared-memory radix-2 IFFT (cols)
//                               -> writes oceanDispTex (R=h, G=Dx, B=Dz, A=0)
//     5. cs_ocean_normals    -> computes exact periodic displaced normal + Jacobian folding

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

const N: u32 = 256u;
const LOG2_N: u32 = 8u;
const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const GRAVITY: f32 = 9.81;
const PATCH_SIZE: f32 = 58.0; // Primary tropical swell patch size in meters

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var inTex: texture_2d<f32>;
@group(0) @binding(2) var outTex: texture_storage_2d<rgba16float, write>;

fn hash22(p: vec2<f32>) -> vec2<f32> {
  var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

fn gaussianComplex(coord: vec2<f32>, seedOffset: vec2<f32>) -> vec2<f32> {
  let u = max(vec2<f32>(1e-5), hash22(coord + seedOffset));
  let mag = sqrt(-2.0 * log(u.x));
  let ang = TWO_PI * u.y;
  return vec2<f32>(mag * cos(ang), mag * sin(ang));
}

fn phillipsSpectrum(k: vec2<f32>, windDir: vec2<f32>, windSpeed: f32) -> f32 {
  let kLen = length(k);
  if (kLen < 1e-4) {
    return 0.0;
  }
  let k2 = kLen * kLen;
  let k4 = k2 * k2;
  let L = (windSpeed * windSpeed) / GRAVITY;
  let kDir = k / kLen;
  let kDotW = dot(kDir, windDir);
  // Directional bias with gentle cross-swell so waves roll naturally toward beach
  let dirFactor = select(0.18, 1.0, kDotW > 0.0) * pow(abs(kDotW), 2.2) + 0.12;
  let damp = exp(-k2 * 0.018);
  let amp = 0.0085;
  return amp * (exp(-1.0 / (k2 * L * L)) / k4) * dirFactor * damp;
}

// ---------------------------------------------------------------------------
// 1. Startup: Generate initial complex spectrum h0(k) and h0*(-k)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_init_h0(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= N || id.y >= N) {
    return;
  }
  let nHalf = f32(N) * 0.5;
  let kx = TWO_PI * (f32(id.x) - nHalf) / PATCH_SIZE;
  let kz = TWO_PI * (f32(id.y) - nHalf) / PATCH_SIZE;
  let k = vec2<f32>(kx, kz);

  // Tropical trade-wind swell rolling gently onshore (+Z toward beach, slight West-East angle)
  let windDir = normalize(vec2<f32>(-0.32, 0.95));
  let windSpeed = 11.5;

  let pPos = sqrt(max(0.0, phillipsSpectrum(k, windDir, windSpeed)) * 0.5);
  let pNeg = sqrt(max(0.0, phillipsSpectrum(-k, windDir, windSpeed)) * 0.5);

  let gPos = gaussianComplex(vec2<f32>(id.xy), vec2<f32>(11.3, 47.9));
  let gNeg = gaussianComplex(vec2<f32>(id.xy), vec2<f32>(91.7, 23.1));

  let h0Pos = gPos * pPos;
  let h0NegConj = vec2<f32>(gNeg.x * pNeg, -gNeg.y * pNeg);
  textureStore(outTex, vec2<i32>(id.xy), vec4<f32>(h0Pos, h0NegConj));
}

// ---------------------------------------------------------------------------
// 2. Per-Frame: Evolve h(k,t) + packed horizontal chop Dx(k,t) + i*Dz(k,t)
// ---------------------------------------------------------------------------
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

@compute @workgroup_size(8, 8, 1)
fn cs_time_spectrum(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= N || id.y >= N) {
    return;
  }
  let nHalf = f32(N) * 0.5;
  let kx = TWO_PI * (f32(id.x) - nHalf) / PATCH_SIZE;
  let kz = TWO_PI * (f32(id.y) - nHalf) / PATCH_SIZE;
  let kLen = length(vec2<f32>(kx, kz));

  let h0 = textureLoad(inTex, vec2<i32>(id.xy), 0);
  let omega = sqrt(GRAVITY * kLen);
  let phase = omega * frame.windParams.w * 1.15;
  let expPos = vec2<f32>(cos(phase), sin(phase));
  let expNeg = vec2<f32>(expPos.x, -expPos.y);

  // h(k, t) = h0(k)*e^{iwt} + h0*(-k)*e^{-iwt}
  let hkt = cmul(h0.xy, expPos) + cmul(h0.zw, expNeg);

  // Horizontal Gerstner-like chop: Dx(k) = -i*(kx/|k|)*h, Dz(k) = -i*(kz/|k|)*h
  // Pack Dx + i*Dz so a single complex IFFT yields real Dx in .z and real Dz in .w!
  var dxDz = vec2<f32>(0.0);
  if (kLen > 1e-4) {
    let invK = 1.0 / kLen;
    // -i * h = (h.y, -h.x)
    let dx = vec2<f32>(hkt.y, -hkt.x) * (kx * invK);
    let dz = vec2<f32>(hkt.y, -hkt.x) * (kz * invK);
    // dx + i * dz = (dx.x - dz.y, dx.y + dz.x)
    dxDz = vec2<f32>(dx.x - dz.y, dx.y + dz.x);
  }

  textureStore(outTex, vec2<i32>(id.xy), vec4<f32>(hkt, dxDz));
}

// ---------------------------------------------------------------------------
// 3 & 4. Workgroup Shared-Memory 256-Point Radix-2 IFFT (Horizontal & Vertical)
// ---------------------------------------------------------------------------
var<workgroup> fftSmem: array<vec4<f32>, 256>;

fn bitReverse8(x: u32) -> u32 {
  var v = x;
  v = ((v & 0x55u) << 1u) | ((v & 0xAAu) >> 1u);
  v = ((v & 0x33u) << 2u) | ((v & 0xCCu) >> 2u);
  v = ((v & 0x0Fu) << 4u) | ((v & 0xF0u) >> 4u);
  return v;
}

fn runWorkgroupIfft256(tid: u32) -> vec4<f32> {
  for (var stage = 0u; stage < LOG2_N; stage++) {
    let halfSpan = 1u << stage;
    let span = halfSpan << 1u;
    let groupIdx = tid / span;
    let localIdx = tid % span;
    let isLower = localIdx < halfSpan;
    let pairBase = groupIdx * span + (localIdx % halfSpan);

    let a = fftSmem[pairBase];
    let b = fftSmem[pairBase + halfSpan];

    let angle = TWO_PI * f32(localIdx % halfSpan) / f32(span);
    let tw = vec2<f32>(cos(angle), sin(angle));
    let bTw = vec4<f32>(cmul(b.xy, tw), cmul(b.zw, tw));

    let res = select(a - bTw, a + bTw, isLower);
    workgroupBarrier();
    fftSmem[tid] = res;
    workgroupBarrier();
  }
  return fftSmem[tid];
}

@compute @workgroup_size(256, 1, 1)
fn cs_fft_horizontal(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let tid = lid.x;
  let row = wid.y;
  let rev = bitReverse8(tid);
  fftSmem[tid] = textureLoad(inTex, vec2<i32>(i32(rev), i32(row)), 0);
  workgroupBarrier();
  let res = runWorkgroupIfft256(tid);
  textureStore(outTex, vec2<i32>(i32(tid), i32(row)), res);
}

@compute @workgroup_size(1, 256, 1)
fn cs_fft_vertical(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let tid = lid.y;
  let col = wid.x;
  let rev = bitReverse8(tid);
  fftSmem[tid] = textureLoad(inTex, vec2<i32>(i32(col), i32(rev)), 0);
  workgroupBarrier();
  let res = runWorkgroupIfft256(tid);

  // Center-shift permutation sign (-1)^(x + y) and amplitude normalization
  let perm = select(-1.0, 1.0, ((col + tid) & 1u) == 0u);
  let scale = perm * 0.082;
  let height = res.x * scale;
  let chopX = res.z * scale * 1.15;
  let chopZ = res.w * scale * 1.15;

  textureStore(outTex, vec2<i32>(i32(col), i32(tid)), vec4<f32>(height, chopX, chopZ, 1.0));
}

// ---------------------------------------------------------------------------
// 5. Compute Exact Displaced Wave Normals & Jacobian Whitecap Folding Factor
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_ocean_normals(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= N || id.y >= N) {
    return;
  }
  let mask = i32(N - 1u);
  let ix = i32(id.x);
  let iy = i32(id.y);

  let dL = textureLoad(inTex, vec2<i32>((ix - 1) & mask, iy), 0);
  let dR = textureLoad(inTex, vec2<i32>((ix + 1) & mask, iy), 0);
  let dD = textureLoad(inTex, vec2<i32>(ix, (iy - 1) & mask), 0);
  let dU = textureLoad(inTex, vec2<i32>(ix, (iy + 1) & mask), 0);

  let texelMeters = PATCH_SIZE / f32(N);
  let inv2d = 1.0 / (2.0 * texelMeters);

  let dHdx = (dR.x - dL.x) * inv2d;
  let dHdz = (dU.x - dD.x) * inv2d;

  let dDxdx = (dR.y - dL.y) * inv2d;
  let dDxdz = (dU.y - dD.y) * inv2d;
  let dDzdx = (dR.z - dL.z) * inv2d;
  let dDzdz = (dU.z - dD.z) * inv2d;

  // Jacobian determinant: values < 0.4 indicate pinching/breaking whitecap crests
  let jxx = 1.0 + dDxdx;
  let jzz = 1.0 + dDzdz;
  let jacobian = jxx * jzz - dDxdz * dDzdx;
  let fold = clamp(1.0 - jacobian, 0.0, 2.0);

  let normal = normalize(vec3<f32>(-dHdx, 1.0, -dHdz));
  textureStore(
    outTex,
    vec2<i32>(ix, iy),
    vec4<f32>(normal.x, normal.z, fold, dR.x)
  );
}
