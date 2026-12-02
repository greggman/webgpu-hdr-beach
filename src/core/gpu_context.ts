import {ResourceAuditor} from './resource_utils';

export type HdrModeOverride = 'auto' | 'hdr' | 'sdr';

export interface DisplayState {
  displaySupportsHdr: boolean;
  canvasHdrActive: boolean;
  canvasFormat: GPUTextureFormat;
  toneMappingMode: GPUCanvasToneMappingMode;
  override: HdrModeOverride;
}

export interface GpuContextOptions {
  canvas: HTMLCanvasElement;
  hdrOverride: HdrModeOverride;
  onUncapturedError: (message: string) => void;
  onDeviceLost: (message: string) => void;
  onDisplayStateChange: (state: DisplayState) => void;
}

export class GpuContextManager {
  readonly device: GPUDevice;
  readonly context: GPUCanvasContext;
  readonly preferredSdrFormat: GPUTextureFormat;
  readonly hdrCanvasFormat: GPUTextureFormat = 'rgba16float';
  readonly auditor = new ResourceAuditor();
  readonly uncapturedErrors: string[] = [];

  private readonly canvas: HTMLCanvasElement;
  private readonly hdrMediaQuery: MediaQueryList;
  private dprMediaQuery: MediaQueryList | null = null;
  private hdrOverride: HdrModeOverride;
  private simulatedDisplayHdr: boolean | null = null;
  private state: DisplayState;
  private readonly onDisplayStateChange: (state: DisplayState) => void;

  private constructor(
    device: GPUDevice,
    context: GPUCanvasContext,
    preferredSdrFormat: GPUTextureFormat,
    options: GpuContextOptions,
  ) {
    this.device = device;
    this.context = context;
    this.preferredSdrFormat = preferredSdrFormat;
    this.canvas = options.canvas;
    this.hdrOverride = options.hdrOverride;
    this.onDisplayStateChange = options.onDisplayStateChange;
    this.hdrMediaQuery = window.matchMedia('(dynamic-range: high)');

    this.state = {
      displaySupportsHdr: this.hdrMediaQuery.matches,
      canvasHdrActive: false,
      canvasFormat: preferredSdrFormat,
      toneMappingMode: 'standard',
      override: this.hdrOverride,
    };

    this.auditor.attach(device);

    device.addEventListener('uncapturederror', event => {
      const msg = `${event.error.constructor.name}: ${event.error.message}`;
      this.uncapturedErrors.push(msg);
      console.error('[WebGPU uncapturederror]', msg);
      options.onUncapturedError(msg);
    });

    void device.lost.then(info => {
      const msg = `WebGPU device lost (${info.reason}): ${info.message}`;
      console.error(msg);
      options.onDeviceLost(msg);
    });

    this.configureCanvas(true);
    this.setupDisplayListeners();
  }

  static async create(options: GpuContextOptions): Promise<GpuContextManager> {
    if (!navigator.gpu) {
      throw new Error(
        'WebGPU is not supported in this browser. Please use a WebGPU-enabled browser.',
      );
    }

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU adapter.');
    }

    const device = await adapter.requestDevice({
      label: 'tropical-beach-gpu-device',
    });

    const context = options.canvas.getContext('webgpu');
    if (!context) {
      throw new Error('Failed to acquire WebGPU canvas context.');
    }

    const preferredSdrFormat = navigator.gpu.getPreferredCanvasFormat();
    return new GpuContextManager(device, context, preferredSdrFormat, options);
  }

  getDisplayState(): DisplayState {
    return {...this.state};
  }

  setHdrOverride(override: HdrModeOverride): DisplayState {
    this.hdrOverride = override;
    this.configureCanvas(false);
    return this.getDisplayState();
  }

  /**
   * Used by automated tests to simulate moving the window between an SDR
   * external display and an HDR built-in display without OS intervention.
   */
  simulateDisplayHdrChange(supportsHdr: boolean | null): DisplayState {
    this.simulatedDisplayHdr = supportsHdr;
    this.configureCanvas(false);
    return this.getDisplayState();
  }

  private getEffectiveDisplayHdr(): boolean {
    if (this.simulatedDisplayHdr !== null) {
      return this.simulatedDisplayHdr;
    }
    return this.hdrMediaQuery.matches;
  }

  private setupDisplayListeners(): void {
    const refresh = () => {
      this.configureCanvas(false);
    };
    this.hdrMediaQuery.addEventListener('change', refresh);
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) {
        refresh();
      }
    });
    window.addEventListener('resize', refresh);
    this.watchDevicePixelRatio(refresh);
  }

  /**
   * Re-watches devicePixelRatio media query so dragging the browser window
   * across displays with differing DPR/HDR capabilities immediately rechecks
   * dynamic-range support even on browsers that delay matchMedia('dynamic-range')
   * events during cross-monitor moves.
   */
  private watchDevicePixelRatio(onChange: () => void): void {
    const bind = () => {
      if (this.dprMediaQuery) {
        this.dprMediaQuery.removeEventListener('change', handleDpr);
      }
      this.dprMediaQuery = window.matchMedia(
        `(resolution: ${window.devicePixelRatio}dppx)`,
      );
      this.dprMediaQuery.addEventListener('change', handleDpr);
    };
    const handleDpr = () => {
      onChange();
      bind();
    };
    bind();
  }

  configureCanvas(force: boolean): void {
    const displaySupportsHdr = this.getEffectiveDisplayHdr();
    const wantHdr =
      this.hdrOverride === 'hdr' ||
      (this.hdrOverride === 'auto' && displaySupportsHdr);

    if (
      !force &&
      this.state.displaySupportsHdr === displaySupportsHdr &&
      this.state.override === this.hdrOverride &&
      this.state.canvasHdrActive === wantHdr
    ) {
      return;
    }

    let canvasHdrActive = false;
    let canvasFormat: GPUTextureFormat = this.preferredSdrFormat;
    let toneMappingMode: GPUCanvasToneMappingMode = 'standard';

    if (wantHdr) {
      try {
        this.context.configure({
          device: this.device,
          format: this.hdrCanvasFormat,
          colorSpace: 'srgb',
          alphaMode: 'opaque',
          toneMapping: {mode: 'extended'},
        });
        const actualConfig = this.context.getConfiguration?.();
        const confirmedExtended =
          !actualConfig ||
          actualConfig.toneMapping?.mode === 'extended' ||
          this.hdrOverride === 'hdr';
        if (confirmedExtended) {
          canvasHdrActive = true;
          canvasFormat = this.hdrCanvasFormat;
          toneMappingMode = 'extended';
        }
      } catch {
        canvasHdrActive = false;
      }
    }

    if (!canvasHdrActive) {
      this.context.configure({
        device: this.device,
        format: this.preferredSdrFormat,
        colorSpace: 'srgb',
        alphaMode: 'opaque',
        toneMapping: {mode: 'standard'},
      });
      canvasFormat = this.preferredSdrFormat;
      toneMappingMode = 'standard';
    }

    this.state = {
      displaySupportsHdr,
      canvasHdrActive,
      canvasFormat,
      toneMappingMode,
      override: this.hdrOverride,
    };
    this.onDisplayStateChange(this.getDisplayState());
  }

  /**
   * Synchronizes canvas backing pixel size with CSS size * DPR (clamped by both
   * maxDpr and an optional maxPixels budget for 4K/5K displays and mobile GPUs)
   * and returns whether dimensions changed.
   */
  syncCanvasSize(
    maxDpr = 2,
    maxPixels = 0,
  ): {
    width: number;
    height: number;
    resized: boolean;
  } {
    let dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    const cssW = Math.max(1, this.canvas.clientWidth);
    const cssH = Math.max(1, this.canvas.clientHeight);
    if (maxPixels > 0 && cssW * cssH * dpr * dpr > maxPixels) {
      dpr = Math.sqrt(maxPixels / (cssW * cssH));
    }
    const width = Math.max(1, Math.round(cssW * dpr));
    const height = Math.max(1, Math.round(cssH * dpr));
    const resized =
      this.canvas.width !== width || this.canvas.height !== height;
    if (resized) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    return {width, height, resized};
  }
}
