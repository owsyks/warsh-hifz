// Browser Warsh Acoustic Phoneme & Tashkeel Recognition Engine
// Runs safisaf5/salam-warsh (fp32 ONNX, 79 MB, trained on 84,331 Warsh clips)
// directly inside the browser via onnxruntime-web WASM with Cache API persistence.
// Supports BOTH unlimited-duration streaming live reveal AND single-word verification.

import { computeWhisperMel, resampleTo16k } from "./mel.js";
import { decodeCTC, verifyRecitation, verifyPrefixRecitation } from "./verifier.js";

const MODEL_URL = "https://huggingface.co/safisaf5/salam-warsh/resolve/main/onnx/model-fp32.onnx";
const MODEL_CACHE = "warsh-acoustic-model-v2";
const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

let ortSession = null;
let loadingPromise = null;

async function fetchModelBytes(onProgress) {
  if ("caches" in window) {
    try {
      const cache = await caches.open(MODEL_CACHE);
      const cached = await cache.match(MODEL_URL);
      if (cached) {
        onProgress?.({ stage: "cache", pct: 100, msg: "تم تحميل نموذج ورش الصوتي من الذاكرة المحلية" });
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch (_) {}
  }

  onProgress?.({ stage: "download", pct: 0, msg: "جارٍ تنزيل نموذج ورش الصوتي الدقيق (79 ميغابايت — مرة واحدة فقط)..." });
  const resp = await fetch(MODEL_URL, { mode: "cors" });
  if (!resp.ok) throw new Error(`تعذر تنزيل النموذج الصوتي (HTTP ${resp.status})`);

  const total = Number(resp.headers.get("content-length")) || 82524290;
  const reader = resp.body?.getReader();
  let bytes;

  if (reader) {
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const pct = Math.min(99, Math.round((loaded / total) * 100));
      onProgress?.({
        stage: "download",
        pct,
        msg: `جارٍ تنزيل نموذج ورش الصوتي... ${pct}% (${(loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB)`
      });
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) { bytes.set(c, offset); offset += c.byteLength; }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
  }

  if ("caches" in window) {
    try {
      const cache = await caches.open(MODEL_CACHE);
      await cache.put(MODEL_URL, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (_) {}
  }
  return bytes;
}

export async function loadWarshModel(onProgress) {
  if (ortSession) return ortSession;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    if (!window.ort) {
      throw new Error("مكتبة onnxruntime-web غير محمّلة");
    }
    window.ort.env.wasm.wasmPaths = ORT_BASE;
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.simd = true;

    const bytes = await fetchModelBytes(onProgress);
    onProgress?.({ stage: "init", pct: 99, msg: "جارٍ تهيئة محرك التحقق الصوتي..." });
    ortSession = await window.ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
    onProgress?.({ stage: "ready", pct: 100, msg: "نموذج ورش الصوتي جاهز (دقة الفونيمات والتشكيل)" });
    return ortSession;
  })();

  try {
    return await loadingPromise;
  } catch (err) {
    loadingPromise = null;
    throw err;
  }
}

export function isModelLoaded() {
  return !!ortSession;
}

function normalizeAudio(samples) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  const out = new Float32Array(samples.length);
  const gain = peak > 0.015 ? Math.min(3.5, 0.85 / peak) : 1.0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i] * gain;
    out[i] = v > 1 ? 1 : v < -1 ? -1 : v;
  }
  return out;
}

async function runWarshCTC(audio16k, onProgress) {
  const session = await loadWarshModel(onProgress);
  const maxSamples = Math.floor(16000 * 28.0);
  const clipped = audio16k.length > maxSamples ? audio16k.subarray(audio16k.length - maxSamples) : audio16k;
  const normalized = normalizeAudio(clipped);

  const t0 = performance.now();
  const { data: melData, frames, paddedDuration } = computeWhisperMel(normalized);
  if (frames < 4) return { decoded: { text: "", chars: [], probs: [], times: [] }, inferenceMs: 0 };

  const melTensor = new window.ort.Tensor("float32", melData, [1, 80, frames]);
  const riwayaTensor = new window.ort.Tensor("int64", BigInt64Array.from([1n]), [1]);
  const outputs = await session.run({ mel: melTensor, riwaya: riwayaTensor });
  const lpTensor = outputs.logprobs || Object.values(outputs)[0];
  const [_, T, V] = lpTensor.dims;

  return {
    decoded: decodeCTC(lpTensor.data, T, V, paddedDuration),
    inferenceMs: Math.round(performance.now() - t0)
  };
}

/**
 * Full-passage or single-word verification (used for single-word repeat mode).
 */
export async function analyzeWarshAudio(audio16k, refWords, opts = {}) {
  const trimmed = trimSilence(audio16k, 16000);
  if (trimmed.length < 16000 * 0.16) {
    throw new Error("التسجيل قصير جدًا أو لم يُلتقط صوت واضح — تكلّم بوضوح قرب الميكروفون");
  }
  const { decoded, inferenceMs } = await runWarshCTC(trimmed, opts.onProgress);
  const verification = verifyRecitation(refWords, decoded, {
    confidenceThreshold: opts.confidenceThreshold ?? 0.70,
    singleWord: !!opts.singleWord
  });
  return {
    ...verification,
    decoded,
    durationSec: trimmed.length / 16000,
    inferenceMs
  };
}

/**
 * Streaming prefix verification for unlimited live recitation & progressive word reveal.
 * Does NOT trim leading silence so `commitTimeSec` aligns 1:1 with the rolling audio anchor.
 */
export async function analyzeWarshStreamSlice(slice16k, upcomingWords, opts = {}) {
  if (!slice16k || slice16k.length < 16000 * 0.35 || !upcomingWords.length) {
    return { matchedCount: 0, words: [], commitCount: 0, commitTimeSec: 0, decoded: { text: "" }, inferenceMs: 0 };
  }
  const { decoded, inferenceMs } = await runWarshCTC(slice16k, opts.onProgress);
  const prefix = verifyPrefixRecitation(upcomingWords, decoded, {
    confidenceThreshold: opts.confidenceThreshold ?? 0.70,
    isFinal: !!opts.isFinal,
    forceAdvance: !!opts.forceAdvance
  });
  return { ...prefix, decoded, inferenceMs };
}

function trimSilence(audio, sr) {
  const win = Math.floor(sr * 0.02);
  let maxRms = 0;
  const energies = [];
  for (let i = 0; i < audio.length; i += win) {
    let sum = 0;
    const end = Math.min(audio.length, i + win);
    for (let j = i; j < end; j++) sum += audio[j] * audio[j];
    const rms = Math.sqrt(sum / Math.max(1, end - i));
    energies.push(rms);
    if (rms > maxRms) maxRms = rms;
  }
  if (maxRms < 0.004) return audio.subarray(0, 0);
  const thr = Math.max(0.004, maxRms * 0.06);
  let first = 0, last = energies.length - 1;
  while (first < energies.length && energies[first] < thr) first++;
  while (last > first && energies[last] < thr) last--;
  const pad = Math.floor(sr * 0.12);
  const start = Math.max(0, first * win - pad);
  const end = Math.min(audio.length, (last + 1) * win + pad);
  return audio.subarray(start, end);
}

/**
 * Unlimited-duration streaming microphone recorder with live 16 kHz rolling buffer.
 * Keeps memory bounded by discarding already-committed audio via `advanceAnchorBySec()`.
 */
export class StreamingMicRecorder {
  constructor({ onLevel, onTick } = {}) {
    this.onLevel = onLevel;
    this.onTick = onTick;
    this.stream = null;
    this.ctx = null;
    this.proc = null;
    this.chunks16k = [];       // Array of Float32Array at 16 kHz
    this.totalSamples = 0;     // Total samples in chunks16k
    this.offsetSamples = 0;    // Start offset inside chunks16k[0]
    this.sampleRate = 16000;
    this.startTime = 0;
    this.timer = null;
    this.active = false;
    this.lastSpeechMs = 0;
    this.hadSpeechSinceAnchor = false;
  }

  async start() {
    if (this.active) return;
    this.chunks16k = [];
    this.totalSamples = 0;
    this.offsetSamples = 0;
    this.hadSpeechSinceAnchor = false;
    this.lastSpeechMs = 0;

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true
      }
    });

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx();
    this.sampleRate = this.ctx.sampleRate;
    const src = this.ctx.createMediaStreamSource(this.stream);
    const proc = this.ctx.createScriptProcessor(4096, 1, 1);
    this.proc = proc;

    proc.onaudioprocess = (e) => {
      if (!this.active) return;
      const input = e.inputBuffer.getChannelData(0);

      // Compute RMS level & simple voice activity detection
      let s = 0;
      for (let i = 0; i < input.length; i += 4) s += input[i] * input[i];
      const rms = Math.sqrt(s / (input.length / 4));
      if (rms > 0.012) {
        this.lastSpeechMs = performance.now();
        this.hadSpeechSinceAnchor = true;
      }
      if (this.onLevel) this.onLevel(Math.min(1, rms * 6));

      // Downsample block immediately to 16 kHz with light anti-alias smoothing
      const block16k = this._downsampleBlock(input, this.sampleRate);
      this.chunks16k.push(block16k);
      this.totalSamples += block16k.length;
    };

    src.connect(proc);
    proc.connect(this.ctx.destination);
    this.active = true;
    this.startTime = performance.now();

    this.timer = setInterval(() => {
      const sec = (performance.now() - this.startTime) / 1000;
      this.onTick?.(sec);
    }, 200);
  }

  _downsampleBlock(input, srcRate) {
    if (srcRate === 16000) {
      const copy = new Float32Array(input.length);
      copy.set(input);
      return copy;
    }
    const ratio = srcRate / 16000;
    const outLen = Math.floor(input.length / ratio);
    const out = new Float32Array(outLen);
    // Box-averaged decimation reduces aliasing when downsampling 44.1/48 kHz -> 16 kHz
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(input.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j++) sum += input[j];
      out[i] = sum / (end - start);
    }
    return out;
  }

  /** Current unverified audio duration in seconds. */
  getSliceDurationSec() {
    return Math.max(0, (this.totalSamples - this.offsetSamples) / 16000);
  }

  /** Milliseconds since last detected speech energy. */
  getSilenceMs() {
    return this.lastSpeechMs ? Math.max(0, performance.now() - this.lastSpeechMs) : 0;
  }

  /** Snapshot current unverified 16 kHz audio slice without stopping the mic. */
  getSlice16k() {
    const len = this.totalSamples - this.offsetSamples;
    if (len <= 0) return new Float32Array(0);
    const out = new Float32Array(len);
    let writePos = 0;
    for (let i = 0; i < this.chunks16k.length; i++) {
      const c = this.chunks16k[i];
      const start = i === 0 ? this.offsetSamples : 0;
      const slice = start > 0 ? c.subarray(start) : c;
      out.set(slice, writePos);
      writePos += slice.length;
    }
    return out;
  }

  /** Slide the rolling anchor forward by `sec` seconds, freeing old audio chunks. */
  advanceAnchorBySec(sec) {
    if (sec <= 0) return;
    let drop = Math.min(this.totalSamples - this.offsetSamples, Math.floor(sec * 16000));
    if (drop <= 0) return;
    this.offsetSamples += drop;
    while (this.chunks16k.length > 0 && this.offsetSamples >= this.chunks16k[0].length) {
      const first = this.chunks16k.shift();
      this.offsetSamples -= first.length;
      this.totalSamples -= first.length;
    }
  }

  /** Stop recording and return any remaining unverified 16 kHz audio slice. */
  async stop() {
    if (!this.active) return new Float32Array(0);
    this.active = false;
    clearInterval(this.timer);
    try { this.proc?.disconnect(); } catch (_) {}
    try { this.stream?.getTracks().forEach(t => t.stop()); } catch (_) {}
    try { await this.ctx?.close(); } catch (_) {}
    const tail = this.getSlice16k();
    this.chunks16k = [];
    this.totalSamples = 0;
    this.offsetSamples = 0;
    return tail;
  }
}
