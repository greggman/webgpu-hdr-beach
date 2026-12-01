// Startup GPU procedural texture baker (Round 1 AAA Overhaul):
// 1. Island Heightfield with radial volcanic flutes, hydraulic gullies & sea-stack islet
// 2. Coral Sand Micro-Grain, Delicate Wind-Dunes & Silica Sparkle
// 3. Fractured Stratified Volcanic Basalt & Coastal Granite PBR
// 4. Multi-Scale Lacy Voronoi Ocean Foam Web (non-grainy cellular lace)
// 5. Refined Weathered Coconut Palm Bark (smooth ring scars + vertical fibers)
// 6. Rich Natural Emerald-Olive Coconut Palm Frond Atlas (1024x512)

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

fn tileRidged2D(uv: vec2<f32>, basePeriod: f32, octaves: i32) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var f = basePeriod;
  var norm = 0.0;
  for (var i = 0; i < octaves; i++) {
    let n = 1.0 - abs(tileNoise2D(uv, f) * 2.0 - 1.0);
    s += a * n * n;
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
  let bayCurve = -0.004 * x * x;
  let gentleWave = 2.4 * sin(x * 0.036 + 0.4) + 1.1 * cos(x * 0.082 - 0.3);
  return clamp(bayCurve + gentleWave, -110.0, 20.0);
}

fn volcanoMassif(
  x: f32,
  z: f32,
  cx: f32,
  cz: f32,
  rx: f32,
  rz: f32,
  maxHeight: f32,
  isMonolith: bool
) -> f32 {
  let dx = (x - cx) / rx;
  let dz = (z - cz) / rz;
  let asymX = dx * 0.88 + dz * 0.22 + (fbm2D(vec2<f32>(x * 0.0038 + 1.1, z * 0.0038 - 2.2), 3) - 0.5) * 0.56;
  let asymZ = dz * 1.12 - dx * 0.18 + (fbm2D(vec2<f32>(x * 0.0038 - 3.3, z * 0.0038 + 1.9), 3) - 0.5) * 0.52;
  let r2 = asymX * asymX + asymZ * asymZ;
  if (r2 > 7.5) {
    return 0.0;
  }
  let envelope = exp(-r2 * 0.88) * (1.0 - smoothstep(4.0, 7.5, r2));
  let angle = atan2(asymZ, asymX);
  let r = sqrt(r2);

  let warp = (fbm2D(vec2<f32>(x * 0.0056 + 2.1, z * 0.0056 - 1.4), 3) - 0.5) * 0.86;
  let s2 = sin((angle + warp) * 2.0 + cx * 0.011);
  let s6 = sin((angle + warp * 1.25) * 6.0 + cx * 0.019);
  let s11 = sin((angle + warp * 1.4) * 11.0 - cx * 0.027);
  let mainSpine = sqrt(s2 * s2 + 0.016);
  let amphitheaterGully = sqrt(s6 * s6 + 0.02);
  let fineChute = sqrt(s11 * s11 + 0.03);
  let gullies =
    0.44 +
    0.28 * pow(mainSpine, 0.62) * smoothstep(0.08, 0.44, r) +
    0.20 * pow(amphitheaterGully, 0.68) * smoothstep(0.14, 0.58, r) +
    0.10 * pow(fineChute, 0.78) * smoothstep(0.20, 0.68, r);

  let ridgeMacro = ridgedFbm2D(vec2<f32>(x * 0.0052 + 1.7, z * 0.0052 - 2.3), 4);
  let ridgeDetail = fbm2D(vec2<f32>(x * 0.0135 - 4.1, z * 0.0135 + 3.7), 3);
  let rawProfile = pow(envelope, select(0.76, 0.64, isMonolith));
  let shoulder = select(
    rawProfile / (1.0 + 0.80 * rawProfile * rawProfile),
    rawProfile / (1.0 + 0.55 * rawProfile * rawProfile),
    isMonolith
  );
  let escBias = 0.82 + 0.28 * smoothstep(-0.6, 0.7, asymX + warp * 0.5);
  let scaleM = select(1.36, 1.32, isMonolith);
  let baseH = maxHeight * scaleM * shoulder * escBias * gullies * (0.42 + 0.46 * ridgeMacro + 0.16 * ridgeDetail);

  return max(0.0, baseH);
}

fn evalIslandHeight(x: f32, z: f32) -> f32 {
  let zShore = shorelineZ(x);
  let dInland = z - zShore;

  var h = 0.0;
  if (dInland >= 0.0) {
    let foreshore = min(dInland, 22.0) * 0.115;
    let backshore = max(0.0, dInland - 22.0) * 0.08 + smoothstep(20.0, 105.0, dInland) * 12.0;
    let duneUndulation = (fbm2D(vec2<f32>(x * 0.018 + 3.1, z * 0.018 - 1.7), 4) - 0.45) * 2.2 * smoothstep(5.0, 28.0, dInland);
    h = foreshore + backshore + duneUndulation;
  } else {
    let seaDist = -dInland;
    let shallow = -min(seaDist, 55.0) * 0.056;
    let dropOff = -max(0.0, seaDist - 55.0) * 0.18;
    let sandBar = 0.34 * sin(seaDist * 0.11 + x * 0.04) * smoothstep(4.0, 24.0, seaDist) * (1.0 - smoothstep(28.0, 65.0, seaDist));
    h = max(-42.0, shallow + dropOff + sandBar);
  }

  let leftHeadland = exp(-((x + 112.0) * (x + 112.0)) / 2400.0 - ((z + 24.0) * (z + 24.0)) / 1800.0) * 9.2;
  let rightHeadland = exp(-((x - 122.0) * (x - 122.0)) / 2600.0 - ((z + 40.0) * (z + 40.0)) / 2000.0) * 8.5;
  let headlandTotal = leftHeadland + rightHeadland;
  if (headlandTotal > 0.001) {
    let rockyNoise = 0.72 + 0.48 * ridgedFbm2D(vec2<f32>(x * 0.045, z * 0.045), 4);
    h += headlandTotal * rockyNoise;
  }

  // Weathered coastal sea-stack islet (craggy flat-shouldered plateau, NOT a smooth cone!)
  let stackDx = (x - 118.0) / 34.0;
  let stackDz = (z + 245.0) / 26.0;
  let stackR2 = stackDx * stackDx + stackDz * stackDz;
  if (stackR2 < 5.5) {
    let stackEnv = exp(-stackR2 * 1.25) * (1.0 - smoothstep(2.2, 5.5, stackR2));
    let flatStep = stackEnv / (1.0 + 0.72 * stackEnv * stackEnv);
    let stackCrag = 0.58 + 0.56 * ridgedFbm2D(vec2<f32>(x * 0.048 + 1.3, z * 0.048 - 0.8), 4);
    h += 42.0 * flatStep * stackCrag;
  }

  let coveMask = smoothstep(95.0, 225.0, length(vec2<f32>(x, z)));
  let coastWarp = fbm2D(vec2<f32>(x * 0.009 + 1.3, z * 0.009 - 2.4), 3) * 4.2;
  let farHeadlandWave = 0.5 + 0.5 * sin(x * 0.017 + coastWarp) * cos(x * 0.007 - 0.8);
  let farSpurs =
    (1.0 - smoothstep(-210.0, -90.0, z - (farHeadlandWave - 0.5) * 95.0)) *
    smoothstep(-470.0, -320.0, z) *
    (0.35 + 0.65 * farHeadlandWave) *
    24.0 *
    (0.65 + 0.45 * fbm2D(vec2<f32>(x * 0.022, z * 0.022), 3));
  let ridgeDistZ = (z + 650.0 - sin(x * 0.0034 + 0.4) * 120.0) / 230.0;
  let ridgeSpanX = max(0.0, abs(x + 140.0) - 520.0) / 280.0;
  let ridgeEnv = exp(-(ridgeDistZ * ridgeDistZ * 1.05 + ridgeSpanX * ridgeSpanX * 1.25));
  var calderaSaddle = 0.0;
  if (ridgeEnv > 0.002) {
    let sw = fbm2D(vec2<f32>(x * 0.0038 + 1.2, z * 0.0038 - 2.1), 3);
    let sc = ridgedFbm2D(vec2<f32>(x * 0.0052 + sw * 0.45, z * 0.0052 - sw * 0.35), 4);
    let undul = 0.62 + 0.38 * sin(x * 0.009 + sw * 2.2);
    calderaSaddle = 148.0 * ridgeEnv * (0.48 + 0.52 * sc) * undul;
  }

  let pHero = volcanoMassif(x, z, -305.0, -595.0, 265.0, 215.0, 315.0, true);
  let pWest = volcanoMassif(x, z, -635.0, -525.0, 290.0, 225.0, 195.0, false);
  let pEast = volcanoMassif(x, z, 25.0, -775.0, 295.0, 220.0, 218.0, false);
  let pFarRight = volcanoMassif(x, z, 435.0, -830.0, 295.0, 215.0, 155.0, false);
  let pRear = volcanoMassif(x, z, -240.0, 225.0, 185.0, 92.0, 74.0, false);
  let peaks = max(max(max(calderaSaddle, pHero), max(pWest, pEast)), max(pFarRight, pRear)) * coveMask;
  h += peaks + farSpurs * coveMask;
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
  let eps = 1.35;
  let hL = evalIslandHeight(wx - eps, wz);
  let hR = evalIslandHeight(wx + eps, wz);
  let hD = evalIslandHeight(wx, wz - eps);
  let hU = evalIslandHeight(wx, wz + eps);
  let n = normalize(vec3<f32>(hL - hR, 2.0 * eps, hD - hU));

  let laplacian = (hL + hR + hD + hU) * 0.25 - h;
  let cavity = clamp(0.5 - laplacian * 0.45, 0.0, 1.0);

  textureStore(outHeightfield, vec2<i32>(id.xy), vec4<f32>(h, n.x, n.z, cavity));
}

// ---------------------------------------------------------------------------
// 2. Photoreal Coral Sand PBR (organic micro-grain, soft dunes & quartz sparkle)
// ---------------------------------------------------------------------------
fn sandHeight(uv: vec2<f32>) -> f32 {
  let warp = vec2<f32>(
    tileFbm2D(uv + vec2<f32>(0.21, 0.67), 4.0, 3),
    tileFbm2D(uv + vec2<f32>(0.63, 0.14), 4.0, 3)
  ) * 0.26;
  // Sculpted organic wind-blown beach ripples + gentle dune billows + fine refined coral sand grain
  // (legible wind ripples in 03-noon & 07-closeup; silky refined micro-grain without asphalt gravel in 01/05!)
  let r1 = pow(sin((uv.y * 4.0 + uv.x * 2.0 + warp.x * 4.8) * 6.2831853) * 0.5 + 0.5, 1.35);
  let r2 = sin((uv.x * 3.0 - uv.y * 3.0 + warp.y * 4.4) * 6.2831853) * 0.5 + 0.5;
  let mound = tileFbm2D(uv + warp * 0.6, 6.0, 4);
  let grainMed = tileFbm2D(uv, 24.0, 4);
  let grainFine = tileNoise2D(uv, 96.0) * 0.6 + tileNoise2D(uv + vec2<f32>(0.13, 0.41), 160.0) * 0.4;
  return r1 * 0.30 + r2 * 0.14 + mound * 0.28 + grainMed * 0.16 + grainFine * 0.12;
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
  let n = normalize(vec3<f32>((hL - hR) * 3.6, (hD - hU) * 3.6, 1.0));
  let grainTone = tileFbm2D(uv, 24.0, 4) * 0.55 + tileNoise2D(uv, 112.0) * 0.45;
  let sparkle = pow(hash21(vec2<f32>(id.xy) * 1.37), 7.5);
  textureStore(
    outU8A,
    vec2<i32>(id.xy),
    vec4<f32>(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, grainTone, sparkle)
  );
}

// ---------------------------------------------------------------------------
// 3. Sharp Fractured Volcanic Basalt & Vertical Fluted Cliff Rock PBR
//    (ZERO horizontal contour stripes — fractured Voronoi blocks + vertical fluting!)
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
  ) * 0.14;
  // Sharp angular fractured volcanic basalt plates + stepped strata crevices + vesicular micro-pitting!
  let vorBlock = tileVoronoi2D(uv + warp * 0.72, 5.0);
  let vorSub = tileVoronoi2D(uv - warp * 0.45 + vec2<f32>(0.31, 0.17), 11.0);
  let vorCrack = smoothstep(0.012, 0.11, vorBlock.y);
  let subCrack = smoothstep(0.015, 0.12, vorSub.y);
  let bevelStep = clamp(vorBlock.x * 1.15, 0.0, 1.0);
  let ridged0 = tileRidged2D(uv + warp, 5.0, 4);
  let ridged1 = tileRidged2D(vec2<f32>(uv.x * 2.0, uv.y * 0.5) - warp * 0.4, 8.0, 4);
  let microPit = tileFbm2D(uv, 44.0, 4);
  let fissure = clamp(vorCrack * 0.58 + subCrack * 0.28 + smoothstep(0.06, 0.36, ridged0) * 0.22, 0.0, 1.0);

  let height = clamp(vorCrack * 0.34 + subCrack * 0.18 + ridged0 * 0.22 + (1.0 - bevelStep) * 0.12 + ridged1 * 0.08 + microPit * 0.06, 0.0, 1.0);
  let rough = clamp(0.74 + 0.18 * (1.0 - vorCrack) + 0.10 * (1.0 - microPit), 0.56, 0.98);
  let moss = smoothstep(0.38, 0.78, tileFbm2D(uv + vec2<f32>(0.4, 0.8), 6.0, 4));
  textureStore(outU8A, vec2<i32>(id.xy), vec4<f32>(height, fissure, rough, moss));
}

// ---------------------------------------------------------------------------
// 4. Multi-Scale Lacy Cellular Ocean Foam Web (clean bubbles, zero static)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_bake_foam(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outU8A);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let warp = vec2<f32>(
    tileFbm2D(uv + vec2<f32>(0.3, 0.1), 5.0, 4),
    tileFbm2D(uv + vec2<f32>(0.8, 0.6), 5.0, 4)
  ) * 0.16;

  // Fine turbulent aerated foam clusters & crisp multi-scale cellular bubble webbing (reticulated lace!)
  let vMacro = tileVoronoi2D(uv + warp, 10.0);
  let vMid = tileVoronoi2D(uv + warp * 0.75 + vec2<f32>(0.37, 0.19), 22.0);
  let vMicro = tileVoronoi2D(uv - warp * 0.4 + vec2<f32>(0.19, 0.71), 40.0);

  let laceMacro = 1.0 - smoothstep(0.015, 0.13, vMacro.y);
  let laceMid = 1.0 - smoothstep(0.015, 0.14, vMid.y);
  let laceMicro = 1.0 - smoothstep(0.02, 0.18, vMicro.y);
  let smoothCloud = tileFbm2D(uv + warp * 1.2, 7.0, 4);
  let fineBubbles = tileFbm2D(uv - warp * 0.5, 28.0, 3);

  let lacy = clamp((laceMacro * 0.52 + laceMid * 0.54 + laceMicro * 0.38) * smoothstep(0.14, 0.66, smoothCloud), 0.0, 1.0);
  let froth = smoothstep(0.18, 0.68, smoothCloud * 0.46 + fineBubbles * 0.30 + lacy * 0.68);
  textureStore(outU8A, vec2<i32>(id.xy), vec4<f32>(lacy, froth, smoothCloud, 1.0));
}

// ---------------------------------------------------------------------------
// 5. Weathered Sun-Bleached Coconut Palm Bark (organic fibrous bark & irregular scars — ZERO zebra stripes!)
// ---------------------------------------------------------------------------
fn barkHeight(uv: vec2<f32>) -> f32 {
  let warp = tileFbm2D(uv, 4.0, 3) * 0.085;
  let freqMod = sin(uv.y * 6.2831853 * 3.0) * 0.38 + sin(uv.y * 6.2831853 * 7.0) * 0.14;
  let ringPhase = fract(uv.y * 14.0 + freqMod + warp * 4.2);
  let ringScar = smoothstep(0.0, 0.26, ringPhase) * (1.0 - smoothstep(0.32, 1.0, ringPhase));
  let vertCracks = tileFbm2D(vec2<f32>(uv.x * 5.0, uv.y * 0.45), 16.0, 4);
  let patchWeather = tileFbm2D(uv + vec2<f32>(0.37, 0.61), 8.0, 4);
  let fine = tileFbm2D(uv, 44.0, 3);
  return clamp(ringScar * 0.28 + vertCracks * 0.38 + patchWeather * 0.20 + fine * 0.14, 0.0, 1.0);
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
  let n = normalize(vec3<f32>((hL - hR) * 2.2, (hD - hU) * 3.2, 1.0));
  let weather = tileFbm2D(uv + vec2<f32>(0.4, 0.2), 6.0, 4);
  textureStore(
    outU8A,
    vec2<i32>(id.xy),
    vec4<f32>(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, h, weather)
  );
}

// ---------------------------------------------------------------------------
// 6. High-Res Organic Coconut Palm Frond Atlas (1024x512, anti-aliased varied leaflets)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_bake_palm_frond(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outU8A);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let u = uv.x;
  let vSigned = (uv.y - 0.5) * 2.0;
  let side = sign(vSigned);
  let absV = abs(vSigned);

  let rachisHalfW = mix(0.056, 0.008, pow(u, 0.72));
  let isRachis = (1.0 - smoothstep(rachisHalfW - 0.006, rachisHalfW + 0.012, absV)) * (1.0 - smoothstep(0.96, 1.0, u));

  let envelope =
    smoothstep(0.03, 0.20, u) *
    pow(clamp(1.0 - max(0.0, (u - 0.28) / 0.72), 0.0, 1.0), 0.50);

  // Lush full overlapping coconut palm leaflets (32 rich feathered pairs -> ZERO sparse starfish look in overview!)
  let baseSweep = absV * mix(0.14, 0.30, u) + absV * absV * 0.15;
  let approxIdx = floor((u - baseSweep) * 32.0);
  let rndPre = hash22(vec2<f32>(approxIdx, side * 7.3 + 3.1));
  let sweep = baseSweep + (rndPre.x - 0.5) * 0.044 * absV;
  let leafCoord = (u - sweep) * 32.0 + select(0.0, 0.42, side < 0.0);
  let leafIdx = floor(leafCoord);
  let leafLocal = fract(leafCoord) - 0.5;

  let rnd = hash22(vec2<f32>(leafIdx, side * 7.3 + 3.1));
  let leafMaxV = envelope * (0.74 + 0.34 * rnd.x);
  // Natural wind-split leaflet gaps break mechanical comb silhouettes!
  let missingGap = smoothstep(0.05, 0.11, rnd.y);

  let alongLeaf = clamp((absV - rachisHalfW * 0.45) / max(0.02, leafMaxV - rachisHalfW * 0.45), 0.0, 1.2);
  let halfLeafWidth = mix(0.46, 0.04, pow(clamp(alongLeaf, 0.0, 1.0), 1.28)) * smoothstep(0.0, 0.05, alongLeaf);
  let leafEdgeDist = abs(leafLocal) - halfLeafWidth;
  let leafAlpha =
    (1.0 - smoothstep(-0.09, 0.11, leafEdgeDist)) *
    (1.0 - smoothstep(0.84, 1.02, alongLeaf)) *
    smoothstep(0.02, 0.07, u) *
    missingGap;

  let alpha = clamp(max(isRachis, leafAlpha), 0.0, 1.0);

  // Deeper, natural tropical coconut-palm chlorophyll (rich emerald-olive, NOT neon lime!)
  let rachisCol = mix(vec3<f32>(0.18, 0.19, 0.06), vec3<f32>(0.11, 0.16, 0.04), u);
  let leafBaseCol = vec3<f32>(0.022, 0.078, 0.015);
  let leafMidCol = vec3<f32>(0.042, 0.125, 0.024);
  let leafTipCol = vec3<f32>(0.082, 0.165, 0.032);

  let midrib = exp(-abs(leafLocal) * 26.0);
  var leafCol = mix(leafBaseCol, leafMidCol, smoothstep(0.0, 0.58, alongLeaf));
  leafCol = mix(leafCol, leafTipCol, smoothstep(0.55, 1.0, alongLeaf) * 0.72 + rnd.x * 0.22);
  leafCol = mix(leafCol, vec3<f32>(0.12, 0.19, 0.045), midrib * 0.32);

  let albedo = mix(leafCol, rachisCol, isRachis);

  let vFoldNx = clamp(leafLocal * 2.2, -0.75, 0.75) * (1.0 - isRachis);
  let vFoldNy = (vSigned * 0.35) * (1.0 - isRachis);
  let n = normalize(vec3<f32>(vFoldNx, vFoldNy, 1.0));
  let sssThickness = mix(0.86, 0.18, isRachis) * (0.72 + 0.28 * alongLeaf);
  let roughness = mix(0.32, 0.66, isRachis) - midrib * 0.08;

  textureStore(outU8A, vec2<i32>(id.xy), vec4<f32>(albedo, alpha));
  textureStore(
    outU8B,
    vec2<i32>(id.xy),
    vec4<f32>(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, sssThickness, clamp(roughness, 0.18, 0.85))
  );
}
