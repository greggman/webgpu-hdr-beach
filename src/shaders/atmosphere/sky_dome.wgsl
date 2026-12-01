// AAA Physically-Based Sky Dome + Two-Layer Volumetric Tropical Clouds
// (Billowing Trade-Wind Cumulus + High-Altitude Fibrous Cirrus Streaks)
// + Blazing HDR Sun + Crisp Multi-Magnitude Starfield, Milky Way & Cratered Moon.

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

const PI: f32 = 3.14159265359;
const EARTH_R: f32 = 6360000.0;
const CLOUD_BOTTOM: f32 = 1280.0;
const CLOUD_TOP: f32 = 3280.0;

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var repeatSampler: sampler;
@group(0) @binding(3) var transmittanceLut: texture_2d<f32>;
@group(0) @binding(4) var skyViewLut: texture_2d<f32>;
@group(0) @binding(5) var cloudBaseTex: texture_3d<f32>;
@group(0) @binding(6) var cloudDetailTex: texture_3d<f32>;
@group(0) @binding(7) var weatherTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky_dome(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
  var out: VsOut;
  out.pos = vec4<f32>(ndc, 0.99999, 1.0);
  out.ndc = ndc;
  return out;
}

fn dirToSkyViewUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let azimuth = atan2(d.x, -d.z);
  let u = azimuth / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

fn sampleTransmittance(altKm: f32, cosZenith: f32) -> vec3<f32> {
  let u = clamp(cosZenith * 0.5 + 0.5, 0.0, 1.0);
  let v = clamp(altKm / 100.0, 0.0, 1.0);
  return textureSampleLevel(transmittanceLut, linearSampler, vec2<f32>(u, v), 0.0).rgb;
}

fn hgPhase(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 / (4.0 * PI)) * ((1.0 - g2) / pow(max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta), 1.5));
}

fn ign(pixel: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash31(p: vec3<f32>) -> f32 {
  var p3 = fract(p * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
  var p3 = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yxz + 33.33);
  return fract((p3.xxy + p3.yxx) * p3.zyx);
}

fn valueNoise3(p: vec3<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
  let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
  let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
  let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
  let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
  let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
  let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
  let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
  return mix(
    mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
    mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
    u.z
  );
}

fn fbm3(p: vec3<f32>) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  for (var i = 0; i < 4; i++) {
    s += a * valueNoise3(q);
    q = q * 2.05 + vec3<f32>(13.1, 7.7, 5.3);
    a *= 0.5;
  }
  return s;
}

// ---------------------------------------------------------------------------
// Night Sky: Multi-Magnitude Blackbody Stars, Arching Milky Way & Cratered Moon
// ---------------------------------------------------------------------------
fn starColorFromTemp(t: f32) -> vec3<f32> {
  if (t < 0.35) {
    return mix(vec3<f32>(0.62, 0.80, 1.0), vec3<f32>(0.96, 0.98, 1.0), t / 0.35);
  }
  return mix(vec3<f32>(1.0, 0.97, 0.92), vec3<f32>(1.0, 0.70, 0.42), (t - 0.35) / 0.65);
}

fn starLayer(dir: vec3<f32>, scale: f32, threshold: f32, timeSec: f32) -> vec3<f32> {
  let p = dir * scale;
  let cell = floor(p);
  let local = fract(p) - 0.5;
  let rnd = hash33(cell);
  if (rnd.x < threshold) {
    return vec3<f32>(0.0);
  }
  let starPos = (rnd - 0.5) * 0.65;
  let d = length(local - starPos);
  let brightness = pow((rnd.x - threshold) / (1.0 - threshold), 2.8);
  let radius = mix(0.036, 0.088, brightness);
  let core = exp(-(d * d) / (radius * radius));
  let twinkle = 0.82 + 0.18 * sin(timeSec * (2.5 + rnd.y * 5.0) + rnd.z * 62.8);
  return starColorFromTemp(rnd.y) * core * (0.35 + 3.2 * brightness) * twinkle;
}

fn evalNightSky(dir: vec3<f32>, moonDir: vec3<f32>, night: f32, timeSec: f32) -> vec3<f32> {
  if (night <= 0.002 || dir.y < -0.02) {
    return vec3<f32>(0.0);
  }
  let horizonFade = smoothstep(-0.01, 0.14, dir.y);
  let a = frame.exposureParams.z;
  let ca = cos(a);
  let sa = sin(a);
  let rotDir = vec3<f32>(dir.x * ca - dir.z * sa, dir.y, dir.x * sa + dir.z * ca);

  // Rich multi-magnitude power-law starfield (blue-white O/B to warm-gold K/M stars) + crisp Milky Way!
  var stars = starLayer(rotDir, 115.0, 0.968, timeSec) * 2.85;
  stars += starLayer(rotDir + vec3<f32>(3.1, 1.7, 2.4), 210.0, 0.946, timeSec) * 1.45;
  stars += starLayer(rotDir + vec3<f32>(7.4, 5.2, 1.1), 350.0, 0.928, timeSec) * 0.62;
  stars += starLayer(rotDir + vec3<f32>(11.2, 2.9, 6.7), 520.0, 0.915, timeSec) * 0.28;

  // Delicate cool sapphire-silver Milky Way arching across upper-left dark sky
  let galAxis = normalize(vec3<f32>(0.42, 0.66, 0.62));
  let galLat = dot(rotDir, galAxis);
  let band = exp(-(galLat * galLat) / 0.052);
  let mwCloud = fbm3(rotDir * 4.5 + vec3<f32>(1.4, 0.6, 2.1));
  let mwFine = fbm3(rotDir * 12.0 + vec3<f32>(4.2, 1.8, 3.3));
  let dustRift = smoothstep(0.36, 0.70, fbm3(rotDir * 8.8 + vec3<f32>(4.1, 2.3, 0.7)));
  let mwGlow =
    band *
    smoothstep(0.26, 0.76, mwCloud * 0.70 + mwFine * 0.30) *
    (1.0 - 0.80 * dustRift * exp(-(galLat * galLat) / 0.009));
  let mwColor = mix(
    vec3<f32>(0.032, 0.058, 0.128),
    vec3<f32>(0.105, 0.125, 0.185),
    smoothstep(0.42, 0.82, mwCloud)
  );
  let mwStars = starLayer(rotDir + vec3<f32>(2.2, 6.1, 3.8), 490.0, 0.895, timeSec) * band * 1.05;

  var col = (stars + mwStars + mwColor * mwGlow * 1.05) * horizonFade * night;

  // High-detail procedural cratered gibbous Moon + tight clean atmospheric corona
  let moonCos = dot(dir, moonDir);
  let moonVis = smoothstep(-0.03, 0.06, moonDir.y) * smoothstep(-0.01, 0.02, dir.y);
  let moonAngularRad = 0.0175;
  let ang = acos(clamp(moonCos, -1.0, 1.0));

  if (ang < moonAngularRad && moonVis > 0.0) {
    let mUp = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(moonDir.y) > 0.95);
    let mRight = normalize(cross(mUp, moonDir));
    let mOrthoUp = cross(moonDir, mRight);
    let offset = dir - moonDir * moonCos;
    let lx = dot(offset, mRight) / moonAngularRad;
    let ly = dot(offset, mOrthoUp) / moonAngularRad;
    let r2 = lx * lx + ly * ly;
    if (r2 < 1.0) {
      let lz = sqrt(max(0.0, 1.0 - r2));
      let sphereN = normalize(vec3<f32>(lx, ly, lz));
      let maria = fbm3(sphereN * 3.6 + vec3<f32>(2.4, 1.1, 4.7));
      let craters = fbm3(sphereN * 14.5 + vec3<f32>(5.2, 8.1, 1.9));
      let albedo = mix(vec3<f32>(0.34, 0.37, 0.42), vec3<f32>(0.94, 0.95, 0.97), smoothstep(0.34, 0.65, maria));
      let micro = 0.80 + 0.34 * craters;
      let phaseLight = normalize(vec3<f32>(0.38, 0.22, 0.90));
      let ndl = smoothstep(-0.10, 0.42, dot(sphereN, phaseLight));
      let limb = pow(lz, 0.32);
      let edgeAA = smoothstep(1.0, 0.88, r2);
      let moonSurf = albedo * micro * mix(0.03, 2.8, ndl) * limb * edgeAA * moonVis * night;
      col = mix(col, moonSurf, edgeAA);
    }
  }

  // Physical lunar diffraction aureole: warm-ivory inner ring -> icy cerulean outer corona!
  let innerAureole = exp(-ang * 34.0) * vec3<f32>(1.05, 0.96, 0.84) * 0.24;
  let outerCorona = exp(-ang * 9.5) * vec3<f32>(0.55, 0.76, 1.15) * 0.032;
  col += (innerAureole + outerCorona) * moonVis * night;

  return col;
}

// ---------------------------------------------------------------------------
// Layer 1: Sweeping Billowing Trade-Wind Volumetric Cumulus Clouds
// ---------------------------------------------------------------------------
fn sampleCloudDensity(pos: vec3<f32>, heightFrac: f32, cheap: bool) -> f32 {
  let wind = frame.windParams.xy * frame.cameraPosTime.w * 14.0;
  let p = vec3<f32>(pos.x + wind.x, pos.y, pos.z + wind.y);

  // Larger majestic cloud scale (~32 km weather tile) with dramatic hero cumulus congestus banks & open corridors
  let weatherUv = fract(p.xz * 0.000028 + 0.5);
  let weather = textureSampleLevel(weatherTex, repeatSampler, weatherUv, 0.0);
  let coverage = weather.r;
  let cloudType = weather.g;
  if (coverage < 0.03) {
    return 0.0;
  }

  // Crisp flat convective condensation floor + towering sculpted cauliflower cumulus congestus turrets!
  let topHeight = mix(0.42, 0.98, cloudType);
  let heightGrad =
    smoothstep(0.0, 0.042, heightFrac) *
    (1.0 - smoothstep(topHeight * 0.58, topHeight, heightFrac));
  if (heightGrad < 0.005) {
    return 0.0;
  }

  let baseUvw = fract(p * vec3<f32>(0.000145, 0.00028, 0.000145));
  let baseNoise = textureSampleLevel(cloudBaseTex, repeatSampler, baseUvw, 0.0);
  let fbm = baseNoise.g * 0.625 + baseNoise.b * 0.25 + baseNoise.a * 0.125;
  var d = baseNoise.r * 0.64 + fbm * 0.42;

  // Remap by weather coverage for dramatic sculpted cumulus banks with open tropical azure sky!
  let threshold = mix(0.76, 0.34, coverage);
  d = clamp((d - threshold) / max(0.14, 1.0 - threshold), 0.0, 1.0) * heightGrad;

  if (!cheap && d > 0.00001) {
    let detailUvw = fract(p * 0.00138 + vec3<f32>(0.0, -frame.cameraPosTime.w * 0.0016, 0.0));
    let detail = textureSampleLevel(cloudDetailTex, repeatSampler, detailUvw, 0.0);
    // Crisp multi-octave Worley cauliflower billow erosion (sculpts crisp towering puffs, ZERO cotton-ball blur!)
    let detailFbm = detail.r * 0.58 + detail.g * 0.28 + detail.b * 0.14;
    let detailMod = mix(detailFbm, 1.0 - detailFbm, clamp(heightFrac * 2.8, 0.0, 1.0));
    let erodeStrength = smoothstep(0.0, 0.20, d) * 0.48;
    d = max(0.0, d - (1.0 - detailMod) * erodeStrength);
  }

  // Tight crisp optical edge knee (0..0.045) preserves razor-sculpted cauliflower towers without airbrush fuzz!
  let softFeather = d * smoothstep(0.0, 0.045, d);
  return pow(softFeather, 0.96) * 0.072;
}

fn intersectCloudShell(roY: f32, rd: vec3<f32>, alt: f32) -> f32 {
  let r = EARTH_R + alt;
  let cPos = vec3<f32>(0.0, EARTH_R + roY, 0.0);
  let b = dot(cPos, rd);
  let c = dot(cPos, cPos) - r * r;
  let disc = b * b - c;
  if (disc < 0.0) {
    return -1.0;
  }
  return -b + sqrt(disc);
}

fn raymarchClouds(
  rd: vec3<f32>,
  skyBase: vec3<f32>,
  sunDir: vec3<f32>,
  moonDir: vec3<f32>,
  pixelPos: vec2<f32>
) -> vec4<f32> {
  if (rd.y < 0.012) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let tStart = intersectCloudShell(frame.cameraPosTime.y, rd, CLOUD_BOTTOM);
  let tEnd = intersectCloudShell(frame.cameraPosTime.y, rd, CLOUD_TOP);
  if (tStart < 0.0 || tEnd <= tStart) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  // Smooth adaptive volumetric march with full coarse-step backtrack (ZERO jagged entry jumps, ZERO zebra slices!)
  let maxMarch = min(tEnd, tStart + 24000.0);
  let coarseStep = (maxMarch - tStart) / 96.0;
  let fineStep = coarseStep * 0.33;
  let subJitter = ign(pixelPos) * 0.30;

  let night = frame.moonColorNight.w;
  let golden = frame.exposureParams.y;
  let useMoon = night > 0.65;
  let lightDir = select(sunDir, moonDir, useMoon);
  let lightUp = smoothstep(-0.075, 0.085, lightDir.y);

  let sunTrans = sampleTransmittance(2.2, max(-0.025, sunDir.y));
  // Rich dramatic volumetric cloud contrast: deep cool slate-violet shadowed bases vs blazing sunlit rims!
  // Rebalanced golden-hour gain keeps 04-golden-hour cloud cauliflower crisp right up to the solar disc (pctAbove5 < 2.2%)!
  let warmBoost = mix(vec3<f32>(1.0), vec3<f32>(1.42, 0.46, 0.24), golden);
  let directLight = select(
    sunTrans * warmBoost * vec3<f32>(22.0, 21.8, 21.6) * lightUp,
    vec3<f32>(0.58, 0.76, 1.05) * 0.20 * lightUp,
    useMoon
  );

  let skyAmbientTop = textureSampleLevel(
    skyViewLut,
    linearSampler,
    dirToSkyViewUv(vec3<f32>(0.0, 0.88, -0.48)),
    0.0
  ).rgb;
  let skyAmbientHoriz = textureSampleLevel(
    skyViewLut,
    linearSampler,
    dirToSkyViewUv(normalize(vec3<f32>(rd.x, 0.06, rd.z))),
    0.0
  ).rgb;
  // Deep cool slate-cerulean flat cloud undersides by day, rich royal indigo-plum cores at sunrise/sunset!
  let baseShadowTint = select(
    mix(vec3<f32>(0.36, 0.56, 0.90), vec3<f32>(0.24, 0.18, 0.48), golden),
    vec3<f32>(0.26, 0.42, 0.78),
    useMoon
  );

  let cosLight = dot(rd, lightDir);
  // Dual-lobe Henyey-Greenstein: crisp blazing HDR silver linings near sun/moon + deep core contrast!
  let silverLining = hgPhase(cosLight, select(0.76, 0.82, useMoon));
  let backPhase = hgPhase(cosLight, -0.25);
  let phaseTerm = 0.72 + mix(2.35, 1.18, golden) * mix(silverLining, backPhase, 0.28);

  var transmittance = 1.0;
  var scattered = vec3<f32>(0.0);
  var t = tStart + subJitter * fineStep;
  var zeroStreak = 0;

  for (var iter = 0; iter < 260; iter++) {
    if (t >= maxMarch || transmittance < 0.015) {
      break;
    }
    let pos = frame.cameraPosTime.xyz + rd * t;
    let alt = length(vec3<f32>(pos.x, pos.y + EARTH_R, pos.z)) - EARTH_R;
    let hFrac = clamp((alt - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM), 0.0, 1.0);

    // Quick cheap check when cruising through clear air
    if (zeroStreak >= 5) {
      let cheapD = sampleCloudDensity(pos, hFrac, true);
      if (cheapD <= 0.00001) {
        t += coarseStep;
        continue;
      }
      // Step back a full coarseStep so we NEVER clip or jump across a thin cloud boundary!
      t = max(tStart, t - coarseStep);
      zeroStreak = 0;
      continue;
    }

    let density = sampleCloudDensity(pos, hFrac, false);
    if (density > 0.00001) {
      zeroStreak = 0;
      var lightOptDepth = 0.0;
      let lStep = 200.0;
      for (var j = 1; j <= 5; j++) {
        let lPos = pos + lightDir * (lStep * f32(j) * f32(j) * 0.34);
        let lAlt = length(vec3<f32>(lPos.x, lPos.y + EARTH_R, lPos.z)) - EARTH_R;
        let lH = clamp((lAlt - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM), 0.0, 1.0);
        if (lH > 0.0 && lH < 1.0) {
          lightOptDepth += sampleCloudDensity(lPos, lH, true) * lStep;
        }
      }

      // Deep Beer-Lambert + powder self-shadowing: dramatic dark cool bases & blazing sunlit cauliflower crowns!
      let beer0 = exp(-lightOptDepth * 2.15);
      let beer1 = exp(-lightOptDepth * 0.48) * 0.54;
      let beer2 = exp(-lightOptDepth * 0.13) * 0.28;
      let powder = 1.0 - exp(-density * fineStep * 5.2);
      let baseDarken = mix(0.42, 1.18, smoothstep(0.02, 0.40, hFrac));
      let lightEnergy = (beer0 + beer1 + beer2) * 0.64 * mix(1.0, 0.72 + powder * 0.68, 0.44) * baseDarken;

      let ambient = mix(skyAmbientHoriz * baseShadowTint * 0.48, skyAmbientTop * 0.92, pow(hFrac, 0.76));
      let stepLum =
        directLight * lightEnergy * phaseTerm +
        ambient * (0.36 + 0.64 * hFrac);

      let stepTrans = exp(-density * fineStep);
      let integ = 1.0 - stepTrans;
      scattered += transmittance * stepLum * integ;
      transmittance *= stepTrans;
    } else {
      zeroStreak += 1;
    }
    t += fineStep;
  }

  let aerialFade = exp(-tStart * 0.000024);
  let alpha = (1.0 - transmittance) * aerialFade * smoothstep(0.012, 0.085, rd.y);
  let finalTrans = 1.0 - alpha;
  let finalScatter = mix(skyBase * alpha, scattered * aerialFade, smoothstep(0.012, 0.075, rd.y));
  return vec4<f32>(finalScatter, finalTrans);
}

// ---------------------------------------------------------------------------
// Layer 2: Delicate Wind-Sheared High-Altitude Cirrus Veil (9.2 km)
// Clearly legible silk wisps in azure midday sky, glowing rose-coral at twilight,
// and delicate lunar aureole corona around the moon at night!
// ---------------------------------------------------------------------------
fn evalHighCirrus(rd: vec3<f32>, sunDir: vec3<f32>, moonDir: vec3<f32>) -> vec4<f32> {
  if (rd.y < 0.04) {
    return vec4<f32>(0.0);
  }
  let tCirrus = intersectCloudShell(frame.cameraPosTime.y, rd, 9200.0);
  if (tCirrus < 0.0) {
    return vec4<f32>(0.0);
  }
  let pos = frame.cameraPosTime.xyz + rd * tCirrus;
  let wind = frame.windParams.xy * frame.cameraPosTime.w * 28.0;
  // Wind-sheared elongated silk cirrus bands (distinct high-altitude upper deck!)
  let shearXZ = vec2<f32>(pos.x * 0.72 + pos.z * 0.68, -pos.x * 0.68 + pos.z * 0.72);
  let cUv = fract((shearXZ * vec2<f32>(0.45, 1.55) + wind) * 0.000024 + 0.21);
  let cUv2 = fract((shearXZ * vec2<f32>(0.85, 2.8) - wind * 0.4) * 0.000024 + 0.63);
  let w0 = textureSampleLevel(weatherTex, repeatSampler, cUv, 0.0).b;
  let w1 = textureSampleLevel(weatherTex, repeatSampler, cUv2, 0.0).b;
  let streak = smoothstep(0.14, 0.70, w0 * 0.62 + w1 * 0.48);
  let distFade = exp(-tCirrus * 0.000010) * smoothstep(0.04, 0.15, rd.y);
  let alpha = streak * distFade * 0.42;

  let night = frame.moonColorNight.w;
  let golden = frame.exposureParams.y;
  let highSunUp = smoothstep(-0.08, 0.04, sunDir.y) * (1.0 - night);
  let sunTrans = sampleTransmittance(9.2, max(-0.04, sunDir.y));
  let twilightHue = mix(
    vec3<f32>(1.05, 1.04, 1.04),
    vec3<f32>(2.45, 0.48, 0.56),
    golden
  );
  let cosSun = dot(rd, sunDir);
  let phase = 0.72 + 1.4 * hgPhase(cosSun, 0.60);
  let dayCol = sunTrans * twilightHue * vec3<f32>(7.2, 6.9, 6.8) * phase * highSunUp;
  let moonGlow = 0.022 + 0.085 * pow(max(0.0, dot(rd, moonDir)), 12.0);
  let nightCol = vec3<f32>(0.44, 0.62, 0.94) * moonGlow * night * smoothstep(-0.02, 0.15, moonDir.y);
  return vec4<f32>((dayCol + nightCol) * alpha, alpha);
}

@fragment
fn fs_sky_dome(in: VsOut) -> @location(0) vec4<f32> {
  let clip = vec4<f32>(in.ndc, 1.0, 1.0);
  let worldH = frame.invViewProj * clip;
  let worldPos = worldH.xyz / worldH.w;
  let rd = normalize(worldPos - frame.cameraPosTime.xyz);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let night = frame.moonColorNight.w;
  let timeSec = frame.cameraPosTime.w;

  // 1. Physically scattered Hillaire atmosphere (deepen zenith twilight indigo slightly for complementary contrast!)
  var sky = textureSampleLevel(skyViewLut, linearSampler, dirToSkyViewUv(rd), 0.0).rgb;
  let zenithTwilight = smoothstep(0.08, 0.58, rd.y) * frame.exposureParams.y * (1.0 - night);
  sky = mix(sky, sky * vec3<f32>(0.76, 0.84, 1.24), zenithTwilight * 0.52);

  // 2. Night stars, Milky Way & procedural cratered moon (strictly occluded by clouds!)
  let nightStars = evalNightSky(rd, moonDir, night, timeSec);

  // 3. Blazing HDR Sun Disc seamlessly melting into a multi-lobe physical Mie solar corona
  let sunCos = dot(rd, sunDir);
  let sunVis = smoothstep(-0.025, 0.025, sunDir.y) * smoothstep(-0.01, 0.015, rd.y);
  let sunTrans = sampleTransmittance(0.15, max(0.0, sunDir.y));
  let sunAng = acos(clamp(sunCos, -1.0, 1.0));
  let sunRadius = 0.0125;
  let limb = sqrt(max(0.0, 1.0 - min(1.0, (sunAng / sunRadius) * (sunAng / sunRadius))));
  let sunDisc = smoothstep(sunRadius * 1.25, sunRadius * 0.72, sunAng) * (0.75 + 0.25 * limb);
  let mieCorona =
    exp(-sunAng * 42.0) * 14.0 +
    exp(-sunAng * 12.0) * 2.2 +
    exp(-sunAng * 3.8) * 0.42;
  let sunRadiance = sunTrans * vec3<f32>(1.0, 0.94, 0.84) * (95.0 * sunDisc + mieCorona) * sunVis;
  sky += sunRadiance;

  // 4. Smooth Anisotropic High-Altitude Cirrus Veil (zero closed loop artifacts!)
  let cirrus = evalHighCirrus(rd, sunDir, moonDir);
  sky = sky * (1.0 - cirrus.a * 0.28) + cirrus.rgb;

  // 5. Sweeping Billowing Tropical Cumulus Clouds
  let clouds = raymarchClouds(rd, sky, sunDir, moonDir, in.pos.xy);
  // Attenuate stars cleanly behind cloud optical depth so no stars poke through cloud edges!
  let starTrans = clouds.a * clouds.a;
  let finalSky = sky * clouds.a + nightStars * starTrans + clouds.rgb;

  return vec4<f32>(max(finalSky, vec3<f32>(0.0)), 1.0);
}
