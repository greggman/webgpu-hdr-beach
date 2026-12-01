// Startup GPU procedural texture baker:
// 1. Island Heightfield + Normals + Erosion/Biome (1024x1024 rgba16float)
// 2. Coral Sand Micro-Grain, Wind Ripples & Sparkle (512x512 rgba8unorm)
// 3. Volcanic Basalt / Granite Rock PBR (512x512 rgba8unorm)
// 4. Lacy Voronoi Ocean Foam Mask (512x512 rgba8unorm)
// 5. Coconut Palm Bark Ring-Scar PBR (512x512 rgba8unorm)
// 6. Coconut Palm Frond Leaflet Atlas Albedo+Alpha & Normal+SSS (1024x512 rgba8unorm)

@group(0) @binding(0) var outHeightfield: texture_storage_2d<rgba16float, write>;
@group(0) @binding(1) var outU8A: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var outU8B: texture_storage_2d<rgba8unorm, write>;

const TERRAIN_MIN_X: f32 = -750.0;
const TERRAIN_MIN_Z: f32 = -1250.0;
const TERRAIN_SIZE: f32 = 1500.0;

fn hash21(p: vec2<f32>) -> f32 {
  let s = sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123;
  return fract(s);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453),
    fract(sin(dot(p, vec2<f32>(269.5, 183.3))) * 43758.5453)
  );
}

fn valueNoise2D(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
}

fn fbm2D(p: vec2<f32>, octaves: i32) -> f32 {
  var sum = 0.0;
  var amp = 0.5;
  var freq = 1.0;
  var norm = 0.0;
  for (var i = 0; i < octaves; i++) {
    sum += amp * valueNoise2D(p * freq);
    norm += amp;
    freq *= 2.03;
    amp *= 0.5;
  }
  return sum / norm;
}

fn ridgedFbm2D(p: vec2<f32>, octaves: i32) -> f32 {
  var sum = 0.0;
  var amp = 0.5;
  var freq = 1.0;
  var weight = 1.0;
  var norm = 0.0;
  for (var i = 0; i < octaves; i++) {
    var n = 1.0 - abs(valueNoise2D(p * freq) * 2.0 - 1.0);
    n = n * n * weight;
    weight = clamp(n * 1.6, 0.0, 1.0);
    sum += n * amp;
    norm += amp;
    freq *= 2.11;
    amp *= 0.5;
  }
  return sum / norm;
}

fn tileNoise2D(uv: vec2<f32>, period: f32) -> f32 {
  let p = uv * period;
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let i00 = i - period * floor(i / period);
  let i10 = (i + vec2<f32>(1.0, 0.0)) - period * floor((i + vec2<f32>(1.0, 0.0)) / period);
  let i01 = (i + vec2<f32>(0.0, 1.0)) - period * floor((i + vec2<f32>(0.0, 1.0)) / period);
  let i11 = (i + vec2<f32>(1.0, 1.0)) - period * floor((i + vec2<f32>(1.0, 1.0)) / period);
  let a = hash21(i00);
  let b = hash21(i10);
  let c = hash21(i01);
  let d = hash21(i11);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn tileFbm2D(uv: vec2<f32>, basePeriod: f32, octaves: i32) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var f = basePeriod;
  var norm = 0.0;
  for (var i = 0; i < octaves; i++) {
    s += a * tileNoise2D(uv, f);
    norm += a;
    f *= 2.0;
    a *= 0.5;
  }
  return s / norm;
}

fn tileVoronoi2D(uv: vec2<f32>, period: f32) -> vec2<f32> {
  let p = uv * period;
  let cell = floor(p);
  let frac = fract(p);
  var f1 = 8.0;
  var f2 = 8.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let off = vec2<f32>(f32(dx), f32(dy));
      let nb = (cell + off) - period * floor((cell + off) / period);
      let pt = off + hash22(nb) - frac;
      let d = dot(pt, pt);
      if (d < f1) {
        f2 = f1;
        f1 = d;
      } else if (d < f2) {
        f2 = d;
      }
    }
  }
  return vec2<f32>(sqrt(f1), sqrt(f2) - sqrt(f1));
}

// ---------------------------------------------------------------------------
// 1. Island Heightfield (mirrors src/scene/island_geography.ts exactly)
// ---------------------------------------------------------------------------
fn shorelineZ(x: f32) -> f32 {
  let bayCurve = -0.0042 * x * x;
  let gentleWave = 2.4 * sin(x * 0.036 + 0.4) + 1.1 * cos(x * 0.082 - 0.3);
  return clamp(bayCurve + gentleWave, -110.0, 20.0);
}

fn volcanoPeak(
  x: f32,
  z: f32,
  cx: f32,
  cz: f32,
  rx: f32,
  rz: f32,
  maxHeight: f32
) -> f32 {
  let dx = (x - cx) / rx;
  let dz = (z - cz) / rz;
  let r2 = dx * dx + dz * dz;
  if (r2 > 7.5) {
    return 0.0;
  }
  let envelope = exp(-r2 * 1.12) * smoothstep(7.5, 4.5, r2);
  let angle = atan2(dz, dx);
  let r = sqrt(r2);
  let flute = 0.76 + 0.24 * sin(angle * 7.0 + r * 3.8 + cx * 0.01) * smoothstep(0.08, 0.55, r);
  let ridge = ridgedFbm2D(vec2<f32>(x * 0.0058 + 1.7, z * 0.0058 - 2.3), 5);
  let sharpProfile = pow(envelope, 0.85);
  return maxHeight * sharpProfile * flute * (0.58 + 0.62 * ridge);
}

fn evalIslandHeight(x: f32, z: f32) -> f32 {
  let zShore = shorelineZ(x);
  let dInland = z - zShore;

  var h = 0.0;
  if (dInland >= 0.0) {
    let foreshore = min(dInland, 22.0) * 0.115;
    let backshore = max(0.0, dInland - 22.0) * 0.085 + smoothstep(18.0, 95.0, dInland) * 14.0;
    let duneUndulation = (fbm2D(vec2<f32>(x * 0.018 + 3.1, z * 0.018 - 1.7), 4) - 0.45) * 2.6 * smoothstep(5.0, 28.0, dInland);
    h = foreshore + backshore + duneUndulation;
  } else {
    let seaDist = -dInland;
    let shallow = -min(seaDist, 55.0) * 0.055;
    let dropOff = -max(0.0, seaDist - 55.0) * 0.18;
    let sandBar = 0.38 * sin(seaDist * 0.11 + x * 0.04) * smoothstep(4.0, 24.0, seaDist) * (1.0 - smoothstep(28.0, 65.0, seaDist));
    h = max(-42.0, shallow + dropOff + sandBar);
  }

  let leftHeadland = exp(-((x + 92.0) * (x + 92.0)) / 2200.0 - ((z + 18.0) * (z + 18.0)) / 1800.0) * 11.5;
  let rightHeadland = exp(-((x - 108.0) * (x - 108.0)) / 2600.0 - ((z + 36.0) * (z + 36.0)) / 2000.0) * 10.0;
  let headlandTotal = leftHeadland + rightHeadland;
  if (headlandTotal > 0.001) {
    let rockyNoise = 0.72 + 0.48 * ridgedFbm2D(vec2<f32>(x * 0.045, z * 0.045), 4);
    h += headlandTotal * rockyNoise;
  }

  let coveMask = smoothstep(95.0, 220.0, length(vec2<f32>(x, z)));
  let p1 = volcanoPeak(x, z, -340.0, -560.0, 215.0, 195.0, 345.0);
  let p2 = volcanoPeak(x, z, -595.0, -490.0, 235.0, 205.0, 255.0);
  let p3 = volcanoPeak(x, z, -110.0, -790.0, 205.0, 175.0, 215.0);
  let p4 = volcanoPeak(x, z, 445.0, -830.0, 240.0, 195.0, 200.0);
  let p5 = volcanoPeak(x, z, -240.0, 220.0, 180.0, 90.0, 82.0);
  let peaks = max(max(max(p1, p2), max(p3, p4)), p5) * coveMask;
  h += peaks;
  return h;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_heightfield(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outHeightfield);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let wx = TERRAIN_MIN_X + uv.x * TERRAIN_SIZE;
  let wz = TERRAIN_MIN_Z + uv.y * TERRAIN_SIZE;

  let h = evalIslandHeight(wx, wz);
  let eps = 1.45;
  let hL = evalIslandHeight(wx - eps, wz);
  let hR = evalIslandHeight(wx + eps, wz);
  let hD = evalIslandHeight(wx, wz - eps);
  let hU = evalIslandHeight(wx, wz + eps);
  let n = normalize(vec3<f32>(hL - hR, 2.0 * eps, hD - hU));

  // Local curvature/erosion cavity proxy for realistic mountain gully AO & jungle crevices
  let laplacian = (hL + hR + hD + hU) * 0.25 - h;
  let cavity = clamp(0.5 - laplacian * 0.35, 0.0, 1.0);

  textureStore(outHeightfield, vec2<i32>(id.xy), vec4<f32>(h, n.x, n.z, cavity));
}

// ---------------------------------------------------------------------------
// 2. Coral Sand PBR (wind ripples + fine grain + silica sparkle mask)
// ---------------------------------------------------------------------------
fn sandHeight(uv: vec2<f32>) -> f32 {
  let warp = tileFbm2D(uv + vec2<f32>(0.21, 0.67), 4.0, 3) * 0.14;
  // Subtle wind-swept beach ripples
  let ripple = sin((uv.y * 12.0 + uv.x * 2.0 + warp * 8.0) * 6.2831853) * 0.5 + 0.5;
  let grain = tileFbm2D(uv, 32.0, 4);
  let fine = tileNoise2D(uv, 128.0);
  return ripple * 0.52 + grain * 0.30 + fine * 0.18;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_sand_pbr(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outU8A);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let e = 1.0 / f32(dims.x);
  let hL = sandHeight(uv - vec2<f32>(e, 0.0));
  let hR = sandHeight(uv + vec2<f32>(e, 0.0));
  let hD = sandHeight(uv - vec2<f32>(0.0, e));
  let hU = sandHeight(uv + vec2<f32>(0.0, e));
  let n = normalize(vec3<f32>((hL - hR) * 1.6, (hD - hU) * 1.6, 1.0));
  let grainTone = tileFbm2D(uv, 16.0, 4);
  let sparkle = pow(hash21(vec2<f32>(id.xy) * 1.37), 8.0);
  textureStore(
    outU8A,
    vec2<i32>(id.xy),
    vec4<f32>(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, grainTone, sparkle)
  );
}

// ---------------------------------------------------------------------------
// 3. Volcanic Basalt & Coastal Granite Rock PBR
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_bake_rock_pbr(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outU8A);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let warp = vec2<f32>(
    tileFbm2D(uv + vec2<f32>(0.1, 0.3), 4.0, 4),
    tileFbm2D(uv + vec2<f32>(0.7, 0.2), 4.0, 4)
  ) * 0.16;
  let vor0 = tileVoronoi2D(uv + warp, 4.0);
  let strata = sin((uv.y * 10.0 + warp.x * 16.0) * 6.2831853) * 0.5 + 0.5;
  let fbm = tileFbm2D(uv + warp * 0.3, 6.0, 5);
  let microGrain = tileFbm2D(uv, 28.0, 4);
  // Subtle natural fissures (never harsh polygonal giraffe outlines)
  let crack = mix(0.62, 1.0, smoothstep(0.0, 0.065, vor0.y)) * (0.78 + 0.22 * microGrain);
  let height = clamp(fbm * 0.56 + strata * 0.22 + microGrain * 0.22, 0.0, 1.0) * (0.72 + 0.28 * crack);
  let rough = clamp(0.54 + 0.34 * (1.0 - strata) + 0.12 * (1.0 - microGrain), 0.28, 0.96);
  let moss = smoothstep(0.42, 0.84, tileFbm2D(uv + vec2<f32>(0.4, 0.8), 6.0, 4));
  textureStore(outU8A, vec2<i32>(id.xy), vec4<f32>(height, crack, rough, moss));
}

// ---------------------------------------------------------------------------
// 4. Lacy Cellular Ocean Foam Mask
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_bake_foam(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outU8A);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let warp = vec2<f32>(
    tileFbm2D(uv + vec2<f32>(0.3, 0.1), 6.0, 3),
    tileFbm2D(uv + vec2<f32>(0.8, 0.6), 6.0, 3)
  ) * 0.07;

  let vLarge = tileVoronoi2D(uv + warp, 8.0);
  let vMed = tileVoronoi2D(uv + warp * 0.7 + vec2<f32>(0.37, 0.19), 18.0);
  let vFine = tileVoronoi2D(uv + warp * 0.4, 36.0);

  // Thin bright bubble web edges around cellular gaps
  let webLarge = 1.0 - smoothstep(0.03, 0.22, vLarge.y);
  let webMed = 1.0 - smoothstep(0.02, 0.20, vMed.y);
  let webFine = 1.0 - smoothstep(0.02, 0.26, vFine.y);
  let lacy = clamp(webLarge * 0.65 + webMed * 0.55 + webFine * 0.35, 0.0, 1.0);
  let dense = clamp(tileFbm2D(uv + warp, 10.0, 4) * 0.7 + lacy * 0.6, 0.0, 1.0);
  textureStore(outU8A, vec2<i32>(id.xy), vec4<f32>(lacy, dense, webMed, 1.0));
}

// ---------------------------------------------------------------------------
// 5. Coconut Palm Bark (horizontal leaf-scar rings + vertical fibers)
// ---------------------------------------------------------------------------
fn barkHeight(uv: vec2<f32>) -> f32 {
  let warp = tileFbm2D(uv, 6.0, 3) * 0.06;
  // Asymmetric coconut-palm trunk ring scars (lip + recessed band)
  let ringPhase = fract(uv.y * 16.0 + warp * 3.0);
  let ringScar = smoothstep(0.0, 0.18, ringPhase) * (1.0 - smoothstep(0.18, 0.92, ringPhase));
  let fibers = tileFbm2D(vec2<f32>(uv.x * 3.0, uv.y * 0.5), 16.0, 4);
  let crevices = tileVoronoi2D(vec2<f32>(uv.x * 2.0, uv.y), 12.0).y;
  return clamp(ringScar * 0.58 + fibers * 0.30 + smoothstep(0.0, 0.18, crevices) * 0.12, 0.0, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_palm_bark(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outU8A);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let e = 1.0 / f32(dims.x);
  let h = barkHeight(uv);
  let hL = barkHeight(uv - vec2<f32>(e, 0.0));
  let hR = barkHeight(uv + vec2<f32>(e, 0.0));
  let hD = barkHeight(uv - vec2<f32>(0.0, e));
  let hU = barkHeight(uv + vec2<f32>(0.0, e));
  let n = normalize(vec3<f32>((hL - hR) * 3.2, (hD - hU) * 4.0, 1.0));
  let weather = tileFbm2D(uv + vec2<f32>(0.4, 0.2), 8.0, 4);
  textureStore(
    outU8A,
    vec2<i32>(id.xy),
    vec4<f32>(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, h, weather)
  );
}

// ---------------------------------------------------------------------------
// 6. High-Res Coconut Palm Frond Atlas (1024x512):
//    U = 0..1 along rachis from stem base to drooping tip
//    V = 0..1 across frond width (0.5 = central woody rachis spine)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_bake_palm_frond(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outU8A);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let u = uv.x;
  let vSigned = (uv.y - 0.5) * 2.0; // -1..+1 across frond
  let side = sign(vSigned);
  let absV = abs(vSigned);

  // Tapering central woody rachis spine
  let rachisHalfW = mix(0.055, 0.008, pow(u, 0.72));
  let isRachis = smoothstep(rachisHalfW + 0.012, rachisHalfW - 0.006, absV) * smoothstep(1.0, 0.96, u);

  // Frond outer silhouette envelope (narrow near stem base, lush full midsection, graceful pointed tip)
  let envelope =
    smoothstep(0.04, 0.24, u) *
    pow(clamp(1.0 - max(0.0, (u - 0.32) / 0.68), 0.0, 1.0), 0.55);

  // Individual swept, curved ribbon leaflets (44 pairs along the rachis)
  let sweep = absV * mix(0.11, 0.22, u) + absV * absV * 0.07;
  let leafCoord = (u - sweep) * 44.0 + select(0.0, 0.35, side < 0.0);
  let leafIdx = floor(leafCoord);
  let leafLocal = fract(leafCoord) - 0.5; // -0.5..+0.5 across a single leaflet

  let rnd = hash22(vec2<f32>(leafIdx, side * 7.3 + 3.1));
  // Subtle natural variation in individual leaflet length & wind-split gaps
  let leafMaxV = envelope * (0.82 + 0.24 * rnd.x);
  let missingGap = smoothstep(0.03, 0.06, rnd.y); // Occasional natural wind notch

  // Leaflet tapers smoothly to a sharp point at its tip
  let alongLeaf = clamp((absV - rachisHalfW * 0.5) / max(0.02, leafMaxV - rachisHalfW * 0.5), 0.0, 1.2);
  let halfLeafWidth = mix(0.39, 0.04, pow(clamp(alongLeaf, 0.0, 1.0), 1.35)) * smoothstep(0.0, 0.06, alongLeaf);
  let leafEdgeDist = abs(leafLocal) - halfLeafWidth;
  let leafAlpha =
    smoothstep(0.07, -0.05, leafEdgeDist) *
    smoothstep(1.02, 0.90, alongLeaf) *
    smoothstep(0.03, 0.08, u) *
    missingGap;

  let alpha = clamp(max(isRachis, leafAlpha), 0.0, 1.0);

  // Botanical coconut-palm colors (linear RGB)
  let rachisCol = mix(vec3<f32>(0.24, 0.27, 0.09), vec3<f32>(0.18, 0.28, 0.07), u);
  let leafBaseCol = vec3<f32>(0.055, 0.165, 0.032);
  let leafMidCol = vec3<f32>(0.095, 0.245, 0.045);
  let leafTipCol = vec3<f32>(0.175, 0.305, 0.062);

  // Subtle leaflet midrib highlight & per-leaflet chlorophyll variety
  let midrib = exp(-abs(leafLocal) * 28.0);
  var leafCol = mix(leafBaseCol, leafMidCol, smoothstep(0.0, 0.6, alongLeaf));
  leafCol = mix(leafCol, leafTipCol, smoothstep(0.55, 1.0, alongLeaf) * 0.75 + rnd.x * 0.22);
  leafCol = mix(leafCol, vec3<f32>(0.22, 0.33, 0.08), midrib * 0.35);

  let albedo = mix(leafCol, rachisCol, isRachis);

  // V-folded leaflet cross-section tangent normal + subsurface translucency
  let vFoldNx = clamp(leafLocal * 2.2, -0.75, 0.75) * (1.0 - isRachis);
  let vFoldNy = (vSigned * 0.35) * (1.0 - isRachis);
  let n = normalize(vec3<f32>(vFoldNx, vFoldNy, 1.0));
  let sssThickness = mix(0.88, 0.18, isRachis) * (0.72 + 0.28 * alongLeaf);
  let roughness = mix(0.34, 0.68, isRachis) - midrib * 0.08;

  textureStore(outU8A, vec2<i32>(id.xy), vec4<f32>(albedo, alpha));
  textureStore(
    outU8B,
    vec2<i32>(id.xy),
    vec4<f32>(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, sssThickness, clamp(roughness, 0.18, 0.85))
  );
}
