// Physically-Based 6-Level Karis-Weighted Jimenez (2014) HDR Bloom
// + Subtle Radial Volumetric Crepuscular Sun Shafts.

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
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var srcTex: texture_2d<f32>;
@group(0) @binding(3) var bloomTex: texture_2d<f32>;
@group(0) @binding(4) var resolvedDepthTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bloom(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  var out: VsOut;
  out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  out.uv = vec2<f32>(x, y);
  return out;
}

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn softThreshold(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
  let br = max(c.r, max(c.g, c.b));
  let rq = clamp(br - threshold + knee, 0.0, 2.0 * knee);
  let soft = (rq * rq) / max(1e-5, 4.0 * knee);
  let contrib = max(soft, br - threshold) / max(br, 1e-4);
  // Softly cap extreme outliers before pyramid so single-pixel specular spikes don't ring
  let clamped = min(c * contrib, vec3<f32>(48.0));
  return max(clamped, vec3<f32>(0.0));
}

fn karisWeight(c: vec3<f32>) -> f32 {
  return 1.0 / (1.0 + luma(c) * 0.25);
}

// ---------------------------------------------------------------------------
// 1. Level 0 Prefilter + 13-Tap Karis-Weighted Jimenez Downsample
// ---------------------------------------------------------------------------
@fragment
fn fs_bloom_prefilter(in: VsOut) -> @location(0) vec4<f32> {
  let dims = vec2<f32>(textureDimensions(srcTex));
  let ts = 1.0 / dims;
  let uv = in.uv;

  // Apply physical camera exposure BEFORE bloom thresholding so bloom &
  // postBloomHdrTex operate in consistent display-referred linear HDR units (1.0 = SDR white)
  let expVal = frame.exposureParams.x;
  // Balanced HDR optical threshold (~1.45 day / 1.05 night) blooms blazing sun, wave sparkles & twilight glare cleanly!
  let thresh = mix(1.45, 1.05, frame.moonColorNight.w);
  let knee = 0.40;

  let a = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-2.0, 2.0) * ts, 0.0).rgb * expVal, thresh, knee);
  let b = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(0.0, 2.0) * ts, 0.0).rgb * expVal, thresh, knee);
  let c = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(2.0, 2.0) * ts, 0.0).rgb * expVal, thresh, knee);

  let d = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-2.0, 0.0) * ts, 0.0).rgb * expVal, thresh, knee);
  let e = softThreshold(textureSampleLevel(srcTex, linearSampler, uv, 0.0).rgb * expVal, thresh, knee);
  let f = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(2.0, 0.0) * ts, 0.0).rgb * expVal, thresh, knee);

  let g = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-2.0, -2.0) * ts, 0.0).rgb * expVal, thresh, knee);
  let h = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(0.0, -2.0) * ts, 0.0).rgb * expVal, thresh, knee);
  let i = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(2.0, -2.0) * ts, 0.0).rgb * expVal, thresh, knee);

  let j = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-1.0, 1.0) * ts, 0.0).rgb * expVal, thresh, knee);
  let k = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(1.0, 1.0) * ts, 0.0).rgb * expVal, thresh, knee);
  let l = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-1.0, -1.0) * ts, 0.0).rgb * expVal, thresh, knee);
  let m = softThreshold(textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(1.0, -1.0) * ts, 0.0).rgb * expVal, thresh, knee);

  // 5 Karis-weighted sub-groups kill sub-pixel specular firefly aliasing
  let g0 = (j + k + l + m) * 0.25;
  let g1 = (a + b + d + e) * 0.25;
  let g2 = (b + c + e + f) * 0.25;
  let g3 = (d + e + g + h) * 0.25;
  let g4 = (e + f + h + i) * 0.25;

  let w0 = karisWeight(g0) * 0.5;
  let w1 = karisWeight(g1) * 0.125;
  let w2 = karisWeight(g2) * 0.125;
  let w3 = karisWeight(g3) * 0.125;
  let w4 = karisWeight(g4) * 0.125;
  let wSum = max(1e-5, w0 + w1 + w2 + w3 + w4);

  let outCol = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / wSum;
  return vec4<f32>(outCol, 1.0);
}

// ---------------------------------------------------------------------------
// 2. Levels 1..5 Energy-Conserving 13-Tap Jimenez Downsample
// ---------------------------------------------------------------------------
@fragment
fn fs_bloom_downsample(in: VsOut) -> @location(0) vec4<f32> {
  let dims = vec2<f32>(textureDimensions(srcTex));
  let ts = 1.0 / dims;
  let uv = in.uv;

  let a = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-2.0, 2.0) * ts, 0.0).rgb;
  let b = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(0.0, 2.0) * ts, 0.0).rgb;
  let c = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(2.0, 2.0) * ts, 0.0).rgb;
  let d = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-2.0, 0.0) * ts, 0.0).rgb;
  let e = textureSampleLevel(srcTex, linearSampler, uv, 0.0).rgb;
  let f = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(2.0, 0.0) * ts, 0.0).rgb;
  let g = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-2.0, -2.0) * ts, 0.0).rgb;
  let h = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(0.0, -2.0) * ts, 0.0).rgb;
  let i = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(2.0, -2.0) * ts, 0.0).rgb;
  let j = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-1.0, 1.0) * ts, 0.0).rgb;
  let k = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(1.0, 1.0) * ts, 0.0).rgb;
  let l = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-1.0, -1.0) * ts, 0.0).rgb;
  let m = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(1.0, -1.0) * ts, 0.0).rgb;

  var col = e * 0.125;
  col += (a + c + g + i) * 0.03125;
  col += (b + d + f + h) * 0.0625;
  col += (j + k + l + m) * 0.125;
  return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}

// ---------------------------------------------------------------------------
// 3. 9-Tap 3x3 Tent Upsample (blended additively onto next finer mip)
// ---------------------------------------------------------------------------
@fragment
fn fs_bloom_upsample(in: VsOut) -> @location(0) vec4<f32> {
  let dims = vec2<f32>(textureDimensions(srcTex));
  let ts = 1.35 / dims;
  let uv = in.uv;

  let a = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-ts.x, ts.y), 0.0).rgb;
  let b = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(0.0, ts.y), 0.0).rgb;
  let c = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(ts.x, ts.y), 0.0).rgb;
  let d = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-ts.x, 0.0), 0.0).rgb;
  let e = textureSampleLevel(srcTex, linearSampler, uv, 0.0).rgb;
  let f = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(ts.x, 0.0), 0.0).rgb;
  let g = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(-ts.x, -ts.y), 0.0).rgb;
  let h = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(0.0, -ts.y), 0.0).rgb;
  let i = textureSampleLevel(srcTex, linearSampler, uv + vec2<f32>(ts.x, -ts.y), 0.0).rgb;

  var col = e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i);
  col *= (1.0 / 16.0);
  // Balanced multi-scale decay gives lush radiant solar aureole & diamond glint bloom without veiling haze!
  return vec4<f32>(col * 0.81, 1.0);
}

fn ign(pixel: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

// ---------------------------------------------------------------------------
// 4. Final Pre-Tonemap HDR Composite: Scene + Multi-Scale Bloom + Sun Shafts
// ---------------------------------------------------------------------------
@fragment
fn fs_bloom_composite(in: VsOut) -> @location(0) vec4<f32> {
  // Apply exposure here so postBloomHdrTex holds display-calibrated linear HDR
  // (1.0 = reference SDR diffuse white, >1.0 = genuine HDR highlights & bloom)
  let scene = textureSampleLevel(srcTex, linearSampler, in.uv, 0.0).rgb * frame.exposureParams.x;
  let bloom = textureSampleLevel(bloomTex, linearSampler, in.uv, 0.0).rgb;

  // Physically-weighted HDR optical bloom (rich wide atmospheric sun wrap at sunrise/sunset, crisp sparkles at noon!)
  let bloomStrength = mix(0.046, 0.068, frame.exposureParams.y);
  var color = scene + bloom * bloomStrength;

  // Crisp volumetric crepuscular sun shafts streaming warmly through backlit palm trunk & frond gaps!
  let sunDir = normalize(frame.sunDirElev.xyz);
  let sunInt = frame.sunColorInt.w;
  if (sunInt > 0.1 && sunDir.y > -0.01 && sunDir.y < 0.55) {
    let sunWorld = frame.cameraPosTime.xyz + sunDir * 1000.0;
    let sunClip = frame.viewProj * vec4<f32>(sunWorld, 1.0);
    if (sunClip.w > 0.0) {
      let sunNdc = sunClip.xy / sunClip.w;
      let sunUv = vec2<f32>(sunNdc.x * 0.5 + 0.5, 0.5 - sunNdc.y * 0.5);
      // Fade cleanly if sun is far outside viewport + early-out radial falloff BEFORE ray loop!
      let offScreen = max(abs(sunNdc.x), abs(sunNdc.y));
      let vis = (1.0 - smoothstep(1.05, 1.85, offScreen)) * smoothstep(-0.01, 0.04, sunDir.y) * (1.0 - smoothstep(0.18, 0.52, sunDir.y));
      let radialFalloff = exp(-length((in.uv - sunUv) * vec2<f32>(frame.resolution.x / frame.resolution.y, 1.0)) * 3.2);
      if (vis * radialFalloff > 0.004) {
        let isHigh = frame.clipHdrSplit.w > 0.5;
        let steps = select(8, 14, isHigh);
        let fSteps = f32(steps);
        let delta = (sunUv - in.uv) / fSteps;
        let jit = ign(in.pos.xy);
        var uvStep = in.uv + delta * jit;
        var shaft = 0.0;
        var decay = 1.0;
        let stepDecay = pow(0.91, 24.0 / fSteps);
        let dims = vec2<i32>(textureDimensions(resolvedDepthTex));
        let curDepth = textureLoad(resolvedDepthTex, clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        let curOpenSky = select(0.28, 1.0, curDepth >= 0.9999);
        for (var s = 0; s < steps; s++) {
          let clamped = clamp(uvStep, vec2<f32>(0.0), vec2<f32>(0.999));
          let px = vec2<i32>(clamped * vec2<f32>(dims));
          let d = textureLoad(resolvedDepthTex, px, 0).r;
          let openSky = select(0.0, 1.0, d >= 0.9999);
          shaft += openSky * decay;
          decay *= stepDecay;
          uvStep += delta;
        }
        shaft /= fSteps;
        color += frame.sunColorInt.rgb * shaft * radialFalloff * vis * curOpenSky * mix(0.28, 0.42, frame.exposureParams.y);
      }
    }
  }

  return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
