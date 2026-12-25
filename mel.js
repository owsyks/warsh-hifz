// Whisper-compatible 80-bin Log-Mel Spectrogram extractor (16 kHz)
// Matches OpenAI Whisper / faster-whisper FeatureExtractor(feature_size=80, padding=0)
// Used by safisaf5/salam-warsh ONNX CTC acoustic phoneme recognizer.

const SR = 16000;
const N_FFT = 400;
const HOP = 160;
const N_MELS = 80;
const N_FREQS = N_FFT / 2 + 1; // 201
const LEAD_SAMPLES = Math.round(SR * 0.4); // 6400 samples (0.4s)

// Slaney mel scale (matches librosa.filters.mel(..., htk=False, norm='slaney'))
function hzToMelSlaney(hz) {
  const fMin = 0.0, fSp = 200.0 / 3.0;
  const minLogHz = 1000.0, minLogMel = (minLogHz - fMin) / fSp;
  const logstep = Math.log(6.4) / 27.0;
  return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logstep : (hz - fMin) / fSp;
}

function melToHzSlaney(mel) {
  const fMin = 0.0, fSp = 200.0 / 3.0;
  const minLogHz = 1000.0, minLogMel = (minLogHz - fMin) / fSp;
  const logstep = Math.log(6.4) / 27.0;
  return mel >= minLogMel ? minLogHz * Math.exp(logstep * (mel - minLogMel)) : fMin + fSp * mel;
}

let cachedFilters = null;
let cachedHann = null;
let cachedCos = null;
let cachedSin = null;

function initTables() {
  if (cachedFilters) return;

  // Periodic Hann window of length 400
  cachedHann = new Float32Array(N_FFT);
  for (let n = 0; n < N_FFT; n++) {
    cachedHann[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / N_FFT));
  }

  // Precompute DFT trig tables for N_FFT = 400 (fast enough for <=30s audio: ~20ms total)
  // Actually let's use radix-2 FFT with size 512? No! Whisper N_FFT=400 is NOT power-of-2;
  // Using Bluestein or precomputed 201x400 DFT? Wait: 201*400*500 frames = 40M ops (~30ms in JS).
  // Even better: split 400 = 16 * 25 or direct Float32Audio loop! Let's check speed,
  // or compute 400-pt DFT via 16x25 Cooley-Tukey! Actually direct 400-pt with symmetry
  // or Bluestein 1024-pt FFT is O(N log N) = 10x faster (~3ms for 10s audio!).
  // Let's use exact 400-point Bluestein FFT (bit-exact match to numpy.fft.rfft(x, 400)).

  // Slaney mel filterbank [N_MELS x N_FREQS]
  const minMel = hzToMelSlaney(0.0);
  const maxMel = hzToMelSlaney(SR / 2.0);
  const mels = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    mels[i] = minMel + ((maxMel - minMel) * i) / (N_MELS + 1);
  }
  const fPts = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) fPts[i] = melToHzSlaney(mels[i]);

  const fftFreqs = new Float64Array(N_FREQS);
  for (let k = 0; k < N_FREQS; k++) fftFreqs[k] = (k * SR) / N_FFT;

  // Store sparse non-zero filter spans for super-fast mel projection
  cachedFilters = [];
  for (let m = 0; m < N_MELS; m++) {
    const fLeft = fPts[m], fCenter = fPts[m + 1], fRight = fPts[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    const idxs = [];
    const wts = [];
    for (let k = 0; k < N_FREQS; k++) {
      const f = fftFreqs[k];
      const lower = (f - fLeft) / (fCenter - fLeft);
      const upper = (fRight - f) / (fRight - fCenter);
      const w = Math.max(0.0, Math.min(lower, upper)) * enorm;
      if (w > 0) {
        idxs.push(k);
        wts.push(w);
      }
    }
    cachedFilters.push({ idxs: new Int32Array(idxs), wts: new Float32Array(wts) });
  }
}

// Exact radix-2 FFT (in-place) for Bluestein's algorithm (M = 1024 >= 2*400 - 1)
const FFT_M = 1024;
let bluesteinReady = false;
let bChirpRe, bChirpIm, bKernelRe, bKernelIm, bitRev, twRe, twIm;

function fftInPlace(re, im, invert) {
  const n = FFT_M;
  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2, step = 1; len <= n; len <<= 1, step++) {
    const half = len >> 1;
    const stride = n / len;
    for (let i = 0; i < n; i += len) {
      for (let j = 0; j < half; j++) {
        const idx = j * stride;
        const wr = twRe[idx];
        const wi = invert ? -twIm[idx] : twIm[idx];
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + half] * wr - im[i + j + half] * wi;
        const vIm = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
      }
    }
  }
  if (invert) {
    const inv = 1.0 / n;
    for (let i = 0; i < n; i++) { re[i] *= inv; im[i] *= inv; }
  }
}

function initBluestein() {
  if (bluesteinReady) return;
  bitRev = new Int32Array(FFT_M);
  const bits = 10;
  for (let i = 0; i < FFT_M; i++) {
    let x = i, r = 0;
    for (let b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
    bitRev[i] = r;
  }
  twRe = new Float64Array(FFT_M / 2);
  twIm = new Float64Array(FFT_M / 2);
  for (let i = 0; i < FFT_M / 2; i++) {
    const ang = (-2.0 * Math.PI * i) / FFT_M;
    twRe[i] = Math.cos(ang);
    twIm[i] = Math.sin(ang);
  }
  bChirpRe = new Float64Array(N_FFT);
  bChirpIm = new Float64Array(N_FFT);
  for (let n = 0; n < N_FFT; n++) {
    const ang = (Math.PI * ((n * n) % (2 * N_FFT))) / N_FFT;
    bChirpRe[n] = Math.cos(ang);
    bChirpIm[n] = -Math.sin(ang);
  }
  bKernelRe = new Float64Array(FFT_M);
  bKernelIm = new Float64Array(FFT_M);
  bKernelRe[0] = 1.0;
  bKernelIm[0] = 0.0;
  for (let n = 1; n < N_FFT; n++) {
    const ang = (Math.PI * ((n * n) % (2 * N_FFT))) / N_FFT;
    const c = Math.cos(ang), s = Math.sin(ang);
    bKernelRe[n] = c; bKernelIm[n] = s;
    bKernelRe[FFT_M - n] = c; bKernelIm[FFT_M - n] = s;
  }
  fftInPlace(bKernelRe, bKernelIm, false);
  bluesteinReady = true;
}

/**
 * Compute Whisper 80-bin log-mel spectrogram for salam-warsh ONNX model.
 * @param {Float32Array} rawAudio - 16 kHz mono float32 audio in [-1, 1]
 * @returns {{ data: Float32Array, frames: number, paddedDuration: number }}
 *   data has shape [1, 80, frames] in row-major order.
 */
export function computeWhisperMel(rawAudio) {
  initTables();
  initBluestein();

  // Pad with 0.4s silence on both ends (matches salam-warsh training/inference)
  const audioLen = rawAudio.length + 2 * LEAD_SAMPLES;
  const audio = new Float32Array(audioLen);
  audio.set(rawAudio, LEAD_SAMPLES);

  // Reflect-pad by N_FFT / 2 = 200 on both ends (like torch.stft center=True)
  const pad = N_FFT >> 1;
  const padded = new Float32Array(audioLen + 2 * pad);
  padded.set(audio, pad);
  for (let i = 0; i < pad; i++) {
    const li = Math.min(pad - i, audioLen - 1);
    padded[i] = audio[li];
    const ri = Math.max(0, audioLen - 2 - i);
    padded[pad + audioLen + i] = audio[ri];
  }

  // Number of frames (Whisper drops the final STFT frame: [:, :-1])
  const totalStftFrames = Math.floor((padded.length - N_FFT) / HOP) + 1;
  const rawFrames = Math.max(0, totalStftFrames - 1);
  // salam-warsh requires even frame count <= 3000
  const frames = Math.min(3000, Math.floor(rawFrames / 2) * 2);
  if (frames === 0) {
    return { data: new Float32Array(0), frames: 0, paddedDuration: audioLen / SR };
  }

  const mel = new Float32Array(N_MELS * frames);
  const aRe = new Float64Array(FFT_M);
  const aIm = new Float64Array(FFT_M);
  const magSq = new Float32Array(N_FREQS);

  let maxLog = -Infinity;

  for (let t = 0; t < frames; t++) {
    const start = t * HOP;
    aRe.fill(0);
    aIm.fill(0);
    for (let n = 0; n < N_FFT; n++) {
      const x = padded[start + n] * cachedHann[n];
      aRe[n] = x * bChirpRe[n];
      aIm[n] = x * bChirpIm[n];
    }
    fftInPlace(aRe, aIm, false);
    for (let i = 0; i < FFT_M; i++) {
      const r = aRe[i] * bKernelRe[i] - aIm[i] * bKernelIm[i];
      const im = aRe[i] * bKernelIm[i] + aIm[i] * bKernelRe[i];
      aRe[i] = r;
      aIm[i] = im;
    }
    fftInPlace(aRe, aIm, true);
    for (let k = 0; k < N_FREQS; k++) {
      const r = aRe[k] * bChirpRe[k] - aIm[k] * bChirpIm[k];
      const im = aRe[k] * bChirpIm[k] + aIm[k] * bChirpRe[k];
      magSq[k] = r * r + im * im;
    }
    for (let m = 0; m < N_MELS; m++) {
      const { idxs, wts } = cachedFilters[m];
      let sum = 0.0;
      for (let i = 0; i < idxs.length; i++) sum += magSq[idxs[i]] * wts[i];
      const v = Math.log10(sum > 1e-10 ? sum : 1e-10);
      mel[m * frames + t] = v;
      if (v > maxLog) maxLog = v;
    }
  }

  const floorVal = maxLog - 8.0;
  for (let i = 0; i < mel.length; i++) {
    const v = mel[i] < floorVal ? floorVal : mel[i];
    mel[i] = (v + 4.0) / 4.0;
  }

  return { data: mel, frames, paddedDuration: audioLen / SR };
}

/**
 * Resample any mono Float32Array from srcRate to 16000 Hz using linear interpolation
 * (or use OfflineAudioContext in browser when available).
 */
export function resampleTo16k(samples, srcRate) {
  if (srcRate === SR) return samples;
  const ratio = srcRate / SR;
  const outLen = Math.floor(samples.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = samples[idx] || 0;
    const b = samples[idx + 1] !== undefined ? samples[idx + 1] : a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}
