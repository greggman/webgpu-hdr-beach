export type QualityTier = 'high' | 'mobile';
export type QualityOverride = 'auto' | QualityTier;

export interface QualityProfile {
  tier: QualityTier;
  maxDpr: number;
  maxPixels: number;
  sceneSampleCount: 1 | 4;
  shadowMapSize: number;
  cloudScale: number;
  reflScale: number;
  terrainGridRes: number;
  oceanGridRes: number;
  boulderSubdivisions: number;
  palmTrunkRings: number;
  palmTrunkSegs: number;
  palmFrondSegs: number;
  bloomLevels: number;
  cascade0Stride: number;
  cascade1Stride: number;
}

const HIGH_PROFILE: QualityProfile = {
  tier: 'high',
  maxDpr: 2,
  maxPixels: 2_250_000,
  sceneSampleCount: 4,
  shadowMapSize: 2048,
  cloudScale: 0.5,
  reflScale: 0.5,
  terrainGridRes: 256,
  oceanGridRes: 160,
  boulderSubdivisions: 3,
  palmTrunkRings: 28,
  palmTrunkSegs: 9,
  palmFrondSegs: 9,
  bloomLevels: 6,
  cascade0Stride: 1,
  cascade1Stride: 6,
};

const MOBILE_PROFILE: QualityProfile = {
  tier: 'mobile',
  maxDpr: 1.5,
  maxPixels: 650_000,
  sceneSampleCount: 1,
  shadowMapSize: 1024,
  cloudScale: 0.38,
  reflScale: 0.35,
  terrainGridRes: 176,
  oceanGridRes: 104,
  boulderSubdivisions: 3,
  palmTrunkRings: 20,
  palmTrunkSegs: 7,
  palmFrondSegs: 6,
  bloomLevels: 4,
  cascade0Stride: 2,
  cascade1Stride: 10,
};

function isMobileDevice(): boolean {
  const ua = navigator.userAgent || '';
  if (/iPhone|iPad|iPod|Android|Mobile/i.test(ua)) {
    return true;
  }
  const coarsePointer =
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(pointer: coarse)').matches;
  const smallTouchScreen =
    (navigator.maxTouchPoints || 0) > 1 &&
    Math.min(window.screen.width || 9999, window.screen.height || 9999) <= 1024;
  return coarsePointer || smallTouchScreen;
}

export function detectQualityProfile(
  override: QualityOverride = 'auto',
): QualityProfile {
  const tier: QualityTier =
    override === 'high' || override === 'mobile'
      ? override
      : isMobileDevice()
        ? 'mobile'
        : 'high';
  return tier === 'mobile' ? {...MOBILE_PROFILE} : {...HIGH_PROFILE};
}
