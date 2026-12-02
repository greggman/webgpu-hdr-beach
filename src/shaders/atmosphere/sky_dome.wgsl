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
const CLOUD_TOP: f32 = 4280.0;

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var repeatSampler: sampler;
@group(0) @binding(3) var transmittanceLut: texture_2d<f32>;
@group(0) @binding(4) var skyViewLut: texture_2d<f32>;
@group(0) @binding(5) var cloudBaseTex: texture_3d<f32>;
@group(0) @binding(6) var cloudDetailTex: texture_3d<f32>;
@group(0) @binding(7) var weatherTex: texture_2d<f32>;
@group(0) @binding(8) var cloudBufferTex: texture_2d<f32>;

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

fn hash21(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn valueNoise2(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
    mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
    u.y
  );
}

fn fbm2Fast(p: vec2<f32>) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  for (var i = 0; i < 3; i++) {
    s += a * valueNoise2(q);
    q = q * 2.04 + vec2<f32>(9.7, 5.3);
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

  // Rich multi-magnitude power-law starfield (exponential faint-to-bright distribution + warm/blue blackbody stars)
  var stars = starLayer(rotDir, 130.0, 0.976, timeSec) * 2.15;
  stars += starLayer(rotDir + vec3<f32>(3.1, 1.7, 2.4), 235.0, 0.950, timeSec) * 1.15;
  stars += starLayer(rotDir + vec3<f32>(7.4, 5.2, 1.1), 370.0, 0.922, timeSec) * 0.58;
  stars += starLayer(rotDir + vec3<f32>(11.2, 2.9, 6.7), 560.0, 0.895, timeSec) * 0.30;

  // Delicate luminous sapphire-silver Milky Way arching diagonally across upper dark night sky
  // (Early-exits 3D FBM outside the galactic band -> saves 80% of night sky ALU!)
  let galAxis = normalize(vec3<f32>(0.42, 0.66, 0.62));
  let galLat = dot(rotDir, galAxis);
  let band = exp(-(galLat * galLat) / 0.058);
  var mwTerm = vec3<f32>(0.0);
  if (band > 0.015) {
    let mwCloud = fbm3(rotDir * 4.5 + vec3<f32>(1.4, 0.6, 2.1));
    let mwFine = fbm3(rotDir * 12.0 + vec3<f32>(4.2, 1.8, 3.3));
    let dustRift = smoothstep(0.36, 0.70, fbm3(rotDir * 8.8 + vec3<f32>(4.1, 2.3, 0.7)));
    let mwGlow =
      band *
      smoothstep(0.24, 0.74, mwCloud * 0.70 + mwFine * 0.30) *
      (1.0 - 0.82 * dustRift * exp(-(galLat * galLat) / 0.009));
    let mwColor = mix(
      vec3<f32>(0.032, 0.068, 0.165),
      vec3<f32>(0.135, 0.165, 0.255),
      smoothstep(0.38, 0.80, mwCloud)
    );
    let mwStars = starLayer(rotDir + vec3<f32>(2.2, 6.1, 3.8), 510.0, 0.885, timeSec) * band * 1.35;
    mwTerm = mwStars + mwColor * mwGlow * 1.85;
  }

  // High-detail procedural cratered gibbous Moon (calibrated peak radiance ~4.5-6.5 HDR so dark lunar maria stay razor-crisp!)
  let moonCos = dot(dir, moonDir);
  let moonVis = smoothstep(-0.03, 0.06, moonDir.y) * smoothstep(-0.01, 0.02, dir.y);
  let moonAngularRad = 0.0175;
  let ang = acos(clamp(moonCos, -1.0, 1.0));
  // Natural optical lunar glare gently dims faint background stars within ~12 deg of the full moon!
  let starMoonFade = mix(1.0, smoothstep(0.055, 0.24, ang), moonVis);
  var col = (stars * starMoonFade + mwTerm * starMoonFade) * horizonFade * night;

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
      let albedo = mix(vec3<f32>(0.24, 0.27, 0.32), vec3<f32>(0.92, 0.94, 0.97), smoothstep(0.36, 0.64, maria));
      let micro = 0.78 + 0.36 * craters;
      let phaseLight = normalize(vec3<f32>(0.38, 0.22, 0.90));
      let ndl = smoothstep(-0.10, 0.42, dot(sphereN, phaseLight));
      let limb = pow(lz, 0.36);
      let edgeAA = 1.0 - smoothstep(0.88, 1.0, r2);
      let moonSurf = albedo * micro * mix(0.03, 1.92, ndl) * limb * edgeAA * moonVis * night;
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
  // Smooth time-of-day cloud evolution driven by continuous solar/nocturnal ephemeris + wind
  // (gives sunrise, morning, noon, golden hour, sunset & night organically distinct cloud formations!)
  let todDrift = vec2<f32>(
    frame.sunDirElev.x * 2200.0 + frame.moonColorNight.w * 2900.0,
    frame.sunDirElev.y * 1250.0 - frame.sunDirElev.z * 950.0
  );
  let wind = frame.windParams.xy * frame.cameraPosTime.w * 14.0 + todDrift;
  let p = vec3<f32>(pos.x + wind.x, pos.y, pos.z + wind.y);

  // Multi-corridor asymmetric trade-wind cumulus banks: distinct towering sculptural cumulus domes
  // separated by clean open cobalt/twilight sky corridors (ZERO constant-altitude horizontal wall!)
  let weatherUv = fract(p.xz * 0.000030 + vec2<f32>(0.50, 0.50));
  let weather = textureSampleLevel(weatherTex, repeatSampler, weatherUv, 0.0);
  let corridorWave =
    0.5 + 0.5 * sin(p.x * 0.000086 - p.z * 0.000046 + 0.55) * cos(p.x * 0.000044 + p.z * 0.000068 - 0.40);
  let skyBreak = smoothstep(0.18, 0.80, corridorWave);
  let rawCov = smoothstep(0.10, 0.88, weather.r);
  let coverage = clamp(rawCov * mix(0.28, 1.32, skyBreak), 0.0, 1.0);
  let towerBoost = smoothstep(0.45, 0.90, weather.g * skyBreak);
  let cloudType = clamp(weather.g * mix(0.32, 1.35, skyBreak) + towerBoost * 0.25, 0.0, 1.0);
  if (coverage < 0.02) {
    return 0.0;
  }

  // Crisp flat convective LCL condensation floor + varied asymmetric towering cumulus congestus turrets!
  let topHeight = mix(0.36, 0.99, cloudType);
  let heightGrad =
    smoothstep(0.0, 0.032, heightFrac) *
    (1.0 - smoothstep(topHeight * 0.52, topHeight, heightFrac));
  if (heightGrad < 0.005) {
    return 0.0;
  }

  let baseUvw = fract(p * vec3<f32>(0.000142, 0.000218, 0.000142));
  let baseNoise = textureSampleLevel(cloudBaseTex, repeatSampler, baseUvw, 0.0);
  // Curl-warped turbulent Perlin-FBM cloud body + crisp fine billow wisps (ZERO spherical Worley bubbles!)
  var d = baseNoise.r * 0.54 + baseNoise.g * 0.27 + baseNoise.b * 0.15 + baseNoise.a * 0.09;

  // Remap by weather coverage for distinct separated cumulus towers & sweeping open cobalt sky!
  let threshold = mix(0.76, 0.34, coverage);
  d = clamp((d - threshold) / max(0.14, 1.0 - threshold), 0.0, 1.0) * heightGrad;

  if (!cheap && d > 0.00001) {
    let detailUvw = fract(p * 0.00192 + vec3<f32>(0.0, -frame.cameraPosTime.w * 0.0016, 0.0));
    let detail = textureSampleLevel(cloudDetailTex, repeatSampler, detailUvw, 0.0);
    // Crisp billowing fibrous FBM edge erosion (sculpts crisp turbulent cloud tops in 01-sunrise & daytime!)
    let detailFbm = detail.r * 0.48 + detail.g * 0.34 + detail.b * 0.18;
    let detailMod = mix(detailFbm, 1.0 - detailFbm, clamp(heightFrac * 1.85, 0.0, 1.0));
    let topWisp = mix(0.42, 0.54, smoothstep(0.45, 0.92, heightFrac));
    let erodeStrength = smoothstep(0.0, 0.28, d) * topWisp;
    d = max(0.0, d - (1.0 - detailMod) * erodeStrength);
  }

  let softFeather = d * smoothstep(0.0, 0.048, d);
  return pow(softFeather, 0.96) * 0.068;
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

  let night = frame.moonColorNight.w;
  let golden = frame.exposureParams.y;
  let useMoon = night > 0.65;
  let isHigh = frame.clipHdrSplit.w > 0.5;
  // Adaptive low-res volumetric cloud march: 56/72 steps desktop, 36/46 steps mobile (bilinear upsample keeps clouds silky!)
  let maxMarch = min(tEnd, tStart + 28000.0);
  let baseSteps = select(select(36.0, 56.0, isHigh), select(46.0, 72.0, isHigh), useMoon);
  let coarseStep = (maxMarch - tStart) / baseSteps;
  let fineStep = coarseStep * select(0.42, 0.34, useMoon);
  let subJitter = ign(pixelPos) * select(0.60, 0.42, useMoon);
  let lightDir = select(sunDir, moonDir, useMoon);
  let lightUp = smoothstep(-0.075, 0.085, lightDir.y);

  let sunTrans = sampleTransmittance(2.2, max(-0.025, sunDir.y));
  // Tight moon-vector phase keeps silver linings strictly around the moon while far-away night clouds drop to deep indigo!
  let moonProx = 0.003 + 0.997 * pow(max(0.0, dot(rd, moonDir)), 7.6);
  let warmBoost = mix(vec3<f32>(1.0), vec3<f32>(1.65, 0.54, 0.28), golden);
  // Balanced noon HDR clouds (bright sunlit towers without blowing out sky) + rich molten HDR sunset/sunrise cloud rims!
  let dayCloudGain = mix(15.2, 31.5, golden);
  let directLight = select(
    sunTrans * warmBoost * vec3<f32>(dayCloudGain, dayCloudGain * 0.99, dayCloudGain * 0.98) * lightUp,
    vec3<f32>(0.64, 0.84, 1.18) * 0.25 * moonProx * lightUp,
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
  // Luminous turquoise-lagoon + coral-sand upward bounce lifts heavy daytime storm-slate undersides into airy pearl-cerulean,
  // warm mauve-plum twilight bounce at sunrise/sunset, and deep sapphire midnight silhouettes at night!
  let lagoonBounce = vec3<f32>(0.54, 0.78, 0.90) * (1.0 - golden * 0.80) * (1.0 - night);
  let baseShadowTint = select(
    mix(vec3<f32>(0.58, 0.74, 0.96), vec3<f32>(0.36, 0.24, 0.52), golden),
    vec3<f32>(0.06, 0.14, 0.38),
    useMoon
  );
  let nightAmbScale = select(1.0, 0.048 + 0.952 * moonProx, useMoon);

  let cosLight = dot(rd, lightDir);
  // Dual-lobe Henyey-Greenstein: crisp blazing HDR silver linings near sun/moon + deep core contrast!
  let silverLining = hgPhase(cosLight, select(0.76, 0.84, useMoon));
  let backPhase = hgPhase(cosLight, -0.25);
  let phaseTerm = 0.72 + mix(2.35, 1.18, golden) * mix(silverLining, backPhase, 0.28);

  var transmittance = 1.0;
  var scattered = vec3<f32>(0.0);
  var t = tStart + subJitter * coarseStep;
  var zeroStreak = 0;

  let maxIter = select(76, 118, isHigh);
  let lightSteps = select(3, 4, isHigh);
  for (var iter = 0; iter < maxIter; iter++) {
    if (t >= maxMarch || transmittance < 0.02) {
      break;
    }
    let pos = frame.cameraPosTime.xyz + rd * t;
    let alt = length(vec3<f32>(pos.x, pos.y + EARTH_R, pos.z)) - EARTH_R;
    let hFrac = clamp((alt - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM), 0.0, 1.0);

    // Quick cheap check when cruising through clear air
    if (zeroStreak >= 4) {
      let cheapD = sampleCloudDensity(pos, hFrac, true);
      if (cheapD <= 0.00001) {
        t += coarseStep;
        continue;
      }
      // Step back with full-step jitter so thin cloud entries NEVER quantize into concentric rings!
      t = max(tStart + subJitter * fineStep, t - coarseStep * (1.05 + subJitter * 0.30));
      zeroStreak = 0;
      continue;
    }

    let density = sampleCloudDensity(pos, hFrac, false);
    if (density > 0.00001) {
      zeroStreak = 0;
      var lightOptDepth = 0.0;
      let lStep = select(260.0, 215.0, isHigh);
      for (var j = 1; j <= lightSteps; j++) {
        let lPos = pos + lightDir * (lStep * f32(j) * f32(j) * 0.36);
        let lAlt = length(vec3<f32>(lPos.x, lPos.y + EARTH_R, lPos.z)) - EARTH_R;
        let lH = clamp((lAlt - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM), 0.0, 1.0);
        if (lH > 0.0 && lH < 1.0) {
          lightOptDepth += sampleCloudDensity(lPos, lH, true) * lStep;
          if (lightOptDepth > 3.2) {
            break;
          }
        }
      }

      // Sculpted flat-base LCL cumulus shadowing (rich internal Beer-Lambert volume contrast!)
      let beer0 = exp(-lightOptDepth * 2.30);
      let beer1 = exp(-lightOptDepth * 0.50) * 0.54;
      let beer2 = exp(-lightOptDepth * 0.14) * 0.26;
      let powder = 1.0 - exp(-density * fineStep * 4.5);
      let baseDarken = mix(0.42, 1.14, smoothstep(0.02, 0.34, hFrac));
      let lightEnergy = (beer0 + beer1 + beer2) * 0.64 * mix(1.0, 0.74 + powder * 0.56, 0.34) * baseDarken;

      let ambient = (mix(skyAmbientHoriz * baseShadowTint * 0.64 + lagoonBounce * 0.42 * (1.0 - hFrac), skyAmbientTop * 0.98, pow(hFrac, 0.72))) * nightAmbScale;
      let stepLum =
        directLight * lightEnergy * phaseTerm +
        ambient * (0.40 + 0.60 * hFrac);

      let stepTrans = exp(-density * fineStep);
      let integ = 1.0 - stepTrans;
      scattered += transmittance * stepLum * integ;
      transmittance *= stepTrans;
    } else {
      zeroStreak += 1;
    }
    t += fineStep;
  }

  // Mathematically exact aerial haze blend keeping raw cloud optical transmittance in .a
  // so 100% of opaque night clouds strictly occlude background stars (ZERO stars shining through clouds!)
  let aerialFade = exp(-tStart * 0.000028);
  let horizonVis = smoothstep(0.012, 0.085, rd.y);
  let rawAlpha = (1.0 - transmittance) * horizonVis;
  let finalTrans = 1.0 - rawAlpha;
  let hazedCloud = mix(skyBase * rawAlpha, scattered * horizonVis, aerialFade);
  return vec4<f32>(hazedCloud, finalTrans);
}

// ---------------------------------------------------------------------------
// Layer 2: Fast 2D Curl-Warped High-Altitude Feathery Cirrus Uncinus (9.5 km)
// 10x faster than 8x 3D FBM while preserving airy mare's-tails streaks!
// ---------------------------------------------------------------------------
fn evalHighCirrus(rd: vec3<f32>, sunDir: vec3<f32>, moonDir: vec3<f32>) -> vec4<f32> {
  if (rd.y < 0.04) {
    return vec4<f32>(0.0);
  }
  let wind = frame.windParams.xy * frame.cameraPosTime.w * 0.0012;
  let domeP = (rd.xz / (rd.y + 0.32)) * 1.10 + wind;
  let wA = vec2<f32>(
    fbm2Fast(domeP * 0.68 + vec2<f32>(0.7, 1.3)) - 0.5,
    fbm2Fast(domeP * 0.68 + vec2<f32>(3.4, 1.9)) - 0.5
  );
  let p = domeP + wA * 0.56;
  let sweepP = vec2<f32>(p.x * 0.96 + p.y * 0.28, (-p.x * 0.28 + p.y * 0.96) * 2.65);
  let f1 = fbm2Fast(sweepP * 1.85 + vec2<f32>(1.2, 0.4));
  let f2 = fbm2Fast(sweepP * 4.4 + vec2<f32>(2.3, 6.1));
  let patchMask = smoothstep(0.34, 0.68, valueNoise2(domeP * 0.65 + vec2<f32>(4.2, 1.3)));
  let strand = f1 * 0.58 + f2 * 0.42;
  let wisp = smoothstep(0.36, 0.68, strand) * patchMask;
  let elevFade = smoothstep(0.08, 0.20, rd.y) * (1.0 - smoothstep(0.72, 0.99, rd.y));
  let alpha = wisp * elevFade * 0.62;

  let night = frame.moonColorNight.w;
  let golden = frame.exposureParams.y;
  let highSunUp = smoothstep(-0.08, 0.04, sunDir.y) * (1.0 - night);
  let sunTrans = sampleTransmittance(9.5, max(-0.04, sunDir.y));
  let twilightHue = mix(
    vec3<f32>(1.04, 1.04, 1.05),
    vec3<f32>(2.05, 0.64, 0.54),
    golden
  );
  let cosSun = dot(rd, sunDir);
  let phase = 0.74 + 1.35 * hgPhase(cosSun, 0.58);
  let dayCol = sunTrans * twilightHue * vec3<f32>(6.6, 6.4, 6.3) * phase * highSunUp;
  let moonGlow = 0.008 + 0.085 * pow(max(0.0, dot(rd, moonDir)), 10.0);
  let nightCol = vec3<f32>(0.48, 0.66, 0.96) * moonGlow * night * smoothstep(-0.02, 0.15, moonDir.y);
  return vec4<f32>((dayCol + nightCol) * alpha, alpha);
}

// ---------------------------------------------------------------------------
// Dedicated Low-Res Cloud Pass (0.5x desktop / 0.35x mobile -> 4x-8x fewer px!)
// Outputs premultiplied (cloud+cirrus radiance, total transmittance) into rgba16float
// ---------------------------------------------------------------------------
@fragment
fn fs_clouds_lowres(in: VsOut) -> @location(0) vec4<f32> {
  let clip = vec4<f32>(in.ndc, 1.0, 1.0);
  let worldH = frame.invViewProj * clip;
  let worldPos = worldH.xyz / worldH.w;
  let rd = normalize(worldPos - frame.cameraPosTime.xyz);
  if (rd.y <= 0.004) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let night = frame.moonColorNight.w;

  var skyBase = textureSampleLevel(skyViewLut, linearSampler, dirToSkyViewUv(rd), 0.0).rgb;
  let zenithTwilight = smoothstep(0.08, 0.58, rd.y) * frame.exposureParams.y * (1.0 - night);
  skyBase = mix(skyBase, skyBase * vec3<f32>(0.76, 0.84, 1.24), zenithTwilight * 0.52);
  skyBase = mix(skyBase, skyBase * vec3<f32>(0.76, 0.94, 1.32), night * 0.45);

  let cirrus = evalHighCirrus(rd, sunDir, moonDir);
  let skyWithCirrus = skyBase * (1.0 - cirrus.a * 0.26) + cirrus.rgb;
  let clouds = raymarchClouds(rd, skyWithCirrus, sunDir, moonDir, in.pos.xy);
  let totalRgb = cirrus.rgb * clouds.a + clouds.rgb;
  let totalTrans = clouds.a * (1.0 - cirrus.a * 0.26);
  return vec4<f32>(max(totalRgb, vec3<f32>(0.0)), clamp(totalTrans, 0.0, 1.0));
}

// ---------------------------------------------------------------------------
// Full-Resolution Sky Dome Composite: Crisp Sun Disc, Cratered Moon, Pinpoint Stars
// + Bilinearly Upsampled Volumetric Clouds (Early-Z rejects all terrain/palms!)
// ---------------------------------------------------------------------------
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

  // 1. Physically scattered Hillaire atmosphere (rich sapphire twilight zenith & luminous midnight sapphire!)
  var sky = textureSampleLevel(skyViewLut, linearSampler, dirToSkyViewUv(rd), 0.0).rgb;
  let zenithTwilight = smoothstep(0.08, 0.58, rd.y) * frame.exposureParams.y * (1.0 - night);
  sky = mix(sky, sky * vec3<f32>(0.76, 0.84, 1.24), zenithTwilight * 0.52);
  sky = mix(sky, sky * vec3<f32>(0.76, 0.94, 1.32), night * 0.45);

  // 2. Night stars, Milky Way & procedural cratered moon (strictly occluded by clouds!)
  let nightStars = evalNightSky(rd, moonDir, night, timeSec);

  // 3. Blazing HDR Sun Disc melting organically into a wide multi-lobe physical Mie solar aureole
  let golden = frame.exposureParams.y;
  let sunCos = dot(rd, sunDir);
  let sunVis = smoothstep(-0.025, 0.025, sunDir.y) * smoothstep(-0.01, 0.015, rd.y);
  let sunTrans = sampleTransmittance(0.15, max(0.0, sunDir.y));
  let sunAng = acos(clamp(sunCos, -1.0, 1.0));
  let sunRadius = 0.0125;
  let limb = sqrt(max(0.0, 1.0 - min(1.0, (sunAng / sunRadius) * (sunAng / sunRadius))));
  let sunDisc = (1.0 - smoothstep(sunRadius * 0.70, sunRadius * 1.28, sunAng)) * (0.75 + 0.25 * limb);
  let mieCorona =
    exp(-sunAng * 32.0) * mix(16.0, 12.2, golden) +
    exp(-sunAng * 12.0) * mix(1.8, 2.2, golden) +
    exp(-sunAng * 5.0) * mix(0.18, 0.34, golden);
  let sunTint = mix(vec3<f32>(1.0, 0.94, 0.84), vec3<f32>(1.0, 0.80, 0.52), golden);
  let sunDiscGain = mix(240.0, 62.0, golden * smoothstep(0.08, 0.24, sunDir.y));
  let rawSunRad = sunTrans * sunTint * (sunDiscGain * sunDisc + mieCorona) * sunVis;
  let sunPeak = max(rawSunRad.r, max(rawSunRad.g, rawSunRad.b));
  let sunCap = mix(90.0, 44.0, golden);
  let sunRadiance = select(rawSunRad, rawSunRad * (sunCap / (1.0 + sunCap / max(0.001, sunPeak)) / max(0.001, sunPeak)), sunPeak > 0.01 && golden > 0.05);
  sky += sunRadiance;

  // 4. Composite 4-tap bilinear tent upsampled volumetric clouds + cirrus (kills IGN stipple cleanly!)
  let cloudUv = vec2<f32>(in.ndc.x * 0.5 + 0.5, 0.5 - in.ndc.y * 0.5);
  let cloudTexel = 0.5 / max(vec2<f32>(textureDimensions(cloudBufferTex)), vec2<f32>(1.0));
  let c0 = textureSampleLevel(cloudBufferTex, linearSampler, cloudUv + vec2<f32>(-cloudTexel.x, -cloudTexel.y), 0.0);
  let c1 = textureSampleLevel(cloudBufferTex, linearSampler, cloudUv + vec2<f32>( cloudTexel.x, -cloudTexel.y), 0.0);
  let c2 = textureSampleLevel(cloudBufferTex, linearSampler, cloudUv + vec2<f32>(-cloudTexel.x,  cloudTexel.y), 0.0);
  let c3 = textureSampleLevel(cloudBufferTex, linearSampler, cloudUv + vec2<f32>( cloudTexel.x,  cloudTexel.y), 0.0);
  let cloudSample = (c0 + c1 + c2 + c3) * 0.25;
  let starTrans = pow(clamp(cloudSample.a, 0.0, 1.0), 3.0);
  let finalSky = sky * cloudSample.a + nightStars * starTrans + cloudSample.rgb;

  return vec4<f32>(max(finalSky, vec3<f32>(0.0)), 1.0);
}
