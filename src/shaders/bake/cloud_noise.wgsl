// Startup GPU compute shaders for tileable 3D Perlin-Worley cumulus noise,
// 3D Worley erosion detail, and 2D tropical trade-wind cumulus weather map.

@group(0) @binding(0) var outCloudBase: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(1) var outCloudDetail: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(2) var outWeather: texture_storage_2d<rgba8unorm, write>;

fn hash33(p3: vec3<f32>) -> vec3<f32> {
  var p = fract(p3 * vec3<f32>(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
  var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

fn modulo3(v: vec3<f32>, period: f32) -> vec3<f32> {
  return v - period * floor(v / period);
}

fn tileableGradientNoise3D(p: vec3<f32>, period: f32) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  var res = 0.0;
  for (var dz = 0; dz <= 1; dz++) {
    let wz = select(1.0 - u.z, u.z, dz == 1);
    for (var dy = 0; dy <= 1; dy++) {
      let wy = select(1.0 - u.y, u.y, dy == 1);
      for (var dx = 0; dx <= 1; dx++) {
        let wx = select(1.0 - u.x, u.x, dx == 1);
        let corner = vec3<f32>(f32(dx), f32(dy), f32(dz));
        let cell = modulo3(i + corner, period);
        let grad = normalize(hash33(cell) * 2.0 - 1.0);
        let dist = f - corner;
        res += wx * wy * wz * dot(grad, dist);
      }
    }
  }
  return res * 0.5 + 0.5;
}

fn tileablePerlinFbm3D(uvw: vec3<f32>, basePeriod: f32) -> f32 {
  var sum = 0.0;
  var amp = 0.5;
  var freq = basePeriod;
  var norm = 0.0;
  for (var i = 0; i < 4; i++) {
    sum += amp * tileableGradientNoise3D(uvw * freq, freq);
    norm += amp;
    freq *= 2.0;
    amp *= 0.5;
  }
  return sum / norm;
}

fn tileableWorley3D(uvw: vec3<f32>, period: f32) -> f32 {
  let p = uvw * period;
  let cell = floor(p);
  let frac = fract(p);
  var minDist2 = 4.0;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let offset = vec3<f32>(f32(dx), f32(dy), f32(dz));
        let neighbor = modulo3(cell + offset, period);
        let jitter = hash33(neighbor);
        let diff = offset + jitter - frac;
        minDist2 = min(minDist2, dot(diff, diff));
      }
    }
  }
  return clamp(1.0 - sqrt(minDist2), 0.0, 1.0);
}

fn remap(v: f32, lo: f32, hi: f32, outLo: f32, outHi: f32) -> f32 {
  return outLo + clamp((v - lo) / max(1e-5, hi - lo), 0.0, 1.0) * (outHi - outLo);
}

@compute @workgroup_size(4, 4, 4)
fn cs_bake_cloud_base(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outCloudBase);
  if (id.x >= dims.x || id.y >= dims.y || id.z >= dims.z) {
    return;
  }
  let uvw = (vec3<f32>(id) + 0.5) / vec3<f32>(dims);
  // 3D domain-warped turbulent Perlin-FBM + subtle fine billow Worley (100% KILLS circular Worley soap-bubble shells!)
  let warp = vec3<f32>(
    tileableGradientNoise3D(uvw * 4.0 + vec3<f32>(1.7, 3.1, 0.9), 4.0) - 0.5,
    tileableGradientNoise3D(uvw * 4.0 + vec3<f32>(5.3, 1.4, 2.8), 4.0) - 0.5,
    tileableGradientNoise3D(uvw * 4.0 + vec3<f32>(2.9, 6.2, 4.1), 4.0) - 0.5
  ) * 0.12;
  let wUvw = fract(uvw + warp);
  let perlin = tileablePerlinFbm3D(wUvw, 4.0);
  let billowFbm = tileablePerlinFbm3D(fract(uvw * 2.0 - warp * 1.4), 4.0);
  let wFine = tileableWorley3D(wUvw, 10.0);
  let wMicro = tileableWorley3D(wUvw, 18.0);
  let turb = billowFbm * 0.65 + wFine * 0.24 + wMicro * 0.11;
  let perlinBillow = remap(perlin, (1.0 - turb) * 0.34, 1.0, 0.0, 1.0);
  textureStore(
    outCloudBase,
    vec3<i32>(id),
    vec4<f32>(perlinBillow, perlin, billowFbm, wMicro)
  );
}

@compute @workgroup_size(4, 4, 4)
fn cs_bake_cloud_detail(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outCloudDetail);
  if (id.x >= dims.x || id.y >= dims.y || id.z >= dims.z) {
    return;
  }
  let uvw = (vec3<f32>(id) + 0.5) / vec3<f32>(dims);
  // Curl-warped fibrous Perlin-FBM detail (replaces pure period-4/8/16 spherical Worley bubbles!)
  let curl = vec3<f32>(
    tileableGradientNoise3D(uvw * 4.0 + vec3<f32>(0.4, 2.7, 5.1), 4.0) - 0.5,
    tileableGradientNoise3D(uvw * 4.0 + vec3<f32>(3.8, 0.9, 1.6), 4.0) - 0.5,
    tileableGradientNoise3D(uvw * 4.0 + vec3<f32>(6.1, 4.3, 0.8), 4.0) - 0.5
  ) * 0.18;
  let q = fract(uvw + curl);
  let p0 = tileablePerlinFbm3D(q, 4.0);
  let p1 = tileablePerlinFbm3D(fract(q * 2.0 + vec3<f32>(0.31, 0.17, 0.63)), 4.0);
  let wFine = tileableWorley3D(q, 12.0);
  textureStore(outCloudDetail, vec3<i32>(id), vec4<f32>(p0, p1, wFine, 1.0));
}

fn tileableNoise2D(uv: vec2<f32>, period: f32) -> f32 {
  let p = uv * period;
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let i00 = i - period * floor(i / period);
  let i10 = (i + vec2<f32>(1.0, 0.0)) - period * floor((i + vec2<f32>(1.0, 0.0)) / period);
  let i01 = (i + vec2<f32>(0.0, 1.0)) - period * floor((i + vec2<f32>(0.0, 1.0)) / period);
  let i11 = (i + vec2<f32>(1.0, 1.0)) - period * floor((i + vec2<f32>(1.0, 1.0)) / period);
  let a = hash22(i00).x;
  let b = hash22(i10).x;
  let c = hash22(i01).x;
  let d = hash22(i11).x;
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_weather(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outWeather);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);

  // Multi-scale dramatic tropical sky hierarchy: hero towering cumulus congestus banks
  // separated by sweeping open cobalt/violet sky corridors (period >= 2.0 so tileableNoise2D varies!)
  let warp = vec2<f32>(
    tileableNoise2D(uv + vec2<f32>(0.13, 0.41), 2.0),
    tileableNoise2D(uv + vec2<f32>(0.73, 0.19), 2.0)
  ) * 0.28;

  let continentBank = tileableNoise2D(uv + warp * 0.8 + vec2<f32>(0.17, 0.31), 2.0);
  let mediumBank = tileableNoise2D(uv + warp, 3.0);
  let fineCell = tileableNoise2D(uv + warp * 0.5, 6.0);
  let macroBank = continentBank * 0.50 + mediumBank * 0.32 + fineCell * 0.18;

  // Broken heroic tropical cumulus towers with sweeping clear cobalt sky gaps so mountain skyline breathes!
  let coverage = smoothstep(0.39, 0.73, macroBank);
  // Varied tower heights: tall sunlit cumulus congestus heads beside lower trade-wind humilis puffs
  let cloudType = smoothstep(0.18, 0.80, tileableNoise2D(uv + vec2<f32>(0.42, 0.25), 3.0) * 0.58 + continentBank * 0.42);
  // Elongated wind-sheared high-altitude cirrus streaks (~9 km deck)
  let shearU = uv.x + 0.10 * tileableNoise2D(uv, 2.0);
  let shearV = uv.y + 0.04 * tileableNoise2D(uv + vec2<f32>(0.37, 0.71), 2.0);
  let fbmStreak =
    tileableNoise2D(vec2<f32>(shearU, shearV), 2.0) * 0.46 +
    tileableNoise2D(vec2<f32>(shearU * 1.0, shearV * 4.0), 4.0) * 0.34 +
    tileableNoise2D(vec2<f32>(shearU * 2.0, shearV * 8.0), 8.0) * 0.20;
  let cirrusPatch = smoothstep(0.30, 0.74, tileableNoise2D(uv + vec2<f32>(0.15, 0.62), 2.0));
  let cirrus = pow(clamp((fbmStreak - 0.40) / 0.46, 0.0, 1.0), 1.45) * cirrusPatch;

  textureStore(outWeather, vec2<i32>(id.xy), vec4<f32>(coverage, cloudType, cirrus, 1.0));
}
