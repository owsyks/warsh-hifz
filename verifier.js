// Warsh Quranic Phoneme & Tashkeel Acoustic Verification Engine
// Aligns CTC acoustic phoneme output (safisaf5/salam-warsh) against authentic Warsh
// phonetic references with per-phoneme probability gating & explicit uncertainty reporting.

export const PHONEMES = [
  "ء","ب","ت","ث","ج","ح","خ","د","ذ","ر","ز","س","ش","ص","ض","ط","ظ",
  "ع","غ","ف","ق","ك","ل","م","ن","ه","و","ي","ا","ۦ","ۥ","َ","ُ","ِ",
  "۪","ـ","ٲ","ڇ","ں","۾","ۜ","ؙ"
];

const HARAKAT = new Set(["َ", "ُ", "ِ", "۪"]);
const LONG_VOWELS = new Set(["ا", "و", "ي", "ۦ", "ۥ", "ـ", "ٲ"]);
const TAJWEED_MARKS = new Set(["ڇ", "ں", "۾", "ۜ", "ؙ"]);
const CONSONANTS = new Set([
  "ء","ب","ت","ث","ج","ح","خ","د","ذ","ر","ز","س","ش","ص","ض","ط","ظ",
  "ع","غ","ف","ق","ك","ل","م","ن","ه","و","ي"
]);

const VOWEL_AR = {
  "َ": "فتحة (ـَ)",
  "ُ": "ضمّة (ـُ)",
  "ِ": "كسرة (ـِ)",
  "۪": "تقليل/إمالة"
};

/**
 * Greedy CTC decode with peak probability and timestamps per emitted phoneme.
 * @param {Float32Array} logprobs - flattened [T * 43]
 * @param {number} T - time frames
 * @param {number} V - vocab size (43: blank=0, phonemes 1..42)
 * @param {number} paddedDuration - total audio duration incl. 0.4s lead & trail
 */
export function decodeCTC(logprobs, T, V, paddedDuration) {
  const step = paddedDuration / Math.max(1, T);
  const lead = 0.4;
  const chars = [];
  const probs = [];
  const times = [];

  let prev = 0;
  let runMaxProb = 0;
  let runStart = 0;

  for (let t = 0; t < T; t++) {
    const base = t * V;
    let bestId = 0;
    let bestLp = logprobs[base];
    for (let v = 1; v < V; v++) {
      const lp = logprobs[base + v];
      if (lp > bestLp) {
        bestLp = lp;
        bestId = v;
      }
    }
    const p = Math.exp(bestLp);
    if (bestId !== prev) {
      if (prev !== 0 && chars.length > 0) {
        probs[probs.length - 1] = runMaxProb;
      }
      if (bestId !== 0) {
        chars.push(PHONEMES[bestId - 1]);
        probs.push(p);
        times.push((t + 0.5) * step - lead);
        runMaxProb = p;
        runStart = t;
      }
      prev = bestId;
    } else if (bestId !== 0 && p > runMaxProb) {
      runMaxProb = p;
    }
  }
  if (prev !== 0 && probs.length > 0) {
    probs[probs.length - 1] = runMaxProb;
  }

  return { text: chars.join(""), chars, probs, times };
}

/**
 * Split a Warsh Uthmani Arabic word into grapheme clusters (base letter + combining marks).
 */
export function clusterArabicWord(word) {
  const clusters = [];
  for (const ch of word) {
    const cp = ch.codePointAt(0);
    // Arabic combining marks & Quranic annotation signs
    const isCombining =
      (cp >= 0x0610 && cp <= 0x061a) ||
      (cp >= 0x064b && cp <= 0x065f) ||
      cp === 0x0670 ||
      (cp >= 0x06d6 && cp <= 0x06ed) ||
      (cp >= 0x08d3 && cp <= 0x08ff) ||
      cp === 0x0640;
    if (isCombining && clusters.length > 0) {
      clusters[clusters.length - 1] += ch;
    } else {
      clusters.push(ch);
    }
  }
  return clusters;
}

function isVowel(c) { return HARAKAT.has(c); }
function isConsonant(c) { return CONSONANTS.has(c); }

/**
 * Phoneme-aware Needleman-Wunsch alignment returning edit opcodes
 * [{ tag: 'equal'|'replace'|'delete'|'insert', i1, i2, j1, j2 }]
 */
export function alignPhonemes(ref, hyp) {
  const n = ref.length, m = hyp.length;
  const dp = new Float32Array((n + 1) * (m + 1));
  const bt = new Uint8Array((n + 1) * (m + 1)); // 1=diag, 2=up(del), 3=left(ins)
  const W = m + 1;

  for (let i = 1; i <= n; i++) { dp[i * W] = i; bt[i * W] = 2; }
  for (let j = 1; j <= m; j++) { dp[j] = j; bt[j] = 3; }

  for (let i = 1; i <= n; i++) {
    const rc = ref[i - 1];
    const rv = isVowel(rc);
    for (let j = 1; j <= m; j++) {
      const hc = hyp[j - 1];
      let subCost = 0;
      if (rc !== hc) {
        const hv = isVowel(hc);
        if (rv && hv) subCost = 0.85;            // vowel <-> vowel (haraka confusion)
        else if (!rv && !hv) subCost = 1.25;     // consonant <-> consonant
        else subCost = 2.1;                      // cross-class discourages shift
      }
      const d = dp[(i - 1) * W + (j - 1)] + subCost;
      const u = dp[(i - 1) * W + j] + 1.0;
      const l = dp[i * W + (j - 1)] + 1.0;

      if (d <= u && d <= l) {
        dp[i * W + j] = d; bt[i * W + j] = 1;
      } else if (u <= l) {
        dp[i * W + j] = u; bt[i * W + j] = 2;
      } else {
        dp[i * W + j] = l; bt[i * W + j] = 3;
      }
    }
  }

  // Backtrack
  const rawOps = [];
  let i = n, j = m;
  while (i > 0 || j > 0) {
    const move = bt[i * W + j];
    if (move === 1) {
      rawOps.push({ tag: ref[i - 1] === hyp[j - 1] ? "equal" : "replace", i1: i - 1, i2: i, j1: j - 1, j2: j });
      i--; j--;
    } else if (move === 2) {
      rawOps.push({ tag: "delete", i1: i - 1, i2: i, j1: j, j2: j });
      i--;
    } else {
      rawOps.push({ tag: "insert", i1: i, i2: i, j1: j - 1, j2: j });
      j--;
    }
  }
  rawOps.reverse();

  // Merge adjacent ops of the same tag
  const ops = [];
  for (const op of rawOps) {
    const prev = ops[ops.length - 1];
    if (prev && prev.tag === op.tag) {
      prev.i2 = op.i2;
      prev.j2 = op.j2;
    } else {
      ops.push({ ...op });
    }
  }
  return { ops, distance: dp[n * W + m] };
}

/**
 * Collapse consecutive repeated phonemes (e.g. اااا -> ا) and strip pure length marks
 * to check whether a difference is ONLY duration/madd length vs an actual letter/vowel change.
 */
function collapseRuns(s) {
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (i === 0 || s[i] !== s[i - 1]) out += s[i];
  }
  return out;
}

function stripDurationMarks(s) {
  return collapseRuns(s).replace(/[ڇں۾ؙۜـٲۦۥ]/g, "");
}

/**
 * Map a phoneme offset inside a word to the most likely grapheme cluster index.
 */
function mapPhonemeToCluster(clusters, wordPh, localPhIdx) {
  if (!clusters.length) return 0;
  if (!wordPh.length) return 0;
  const target = wordPh[Math.min(localPhIdx, wordPh.length - 1)];
  const ratio = localPhIdx / Math.max(1, wordPh.length);
  const approxIdx = Math.min(clusters.length - 1, Math.floor(ratio * clusters.length));

  // If the phoneme is a consonant, prefer the nearest cluster whose base letter matches it
  if (isConsonant(target)) {
    let best = approxIdx, bestDist = 99;
    for (let c = 0; c < clusters.length; c++) {
      const base = clusters[c][0]
        .replace(/[أإآٱ]/g, "ا")
        .replace(/[ىے]/g, "ي")
        .replace(/ة/g, "ت");
      const tgt = target === "ء" ? "ا" : target;
      if (base === target || (target === "ء" && /[أإآءؤئ]/.test(clusters[c])) || base === tgt) {
        const d = Math.abs(c - approxIdx);
        if (d < bestDist) { bestDist = d; best = c; }
      }
    }
    if (bestDist <= 2) return best;
  }
  // If haraka, prefer the preceding consonant's cluster
  if (isVowel(target) && localPhIdx > 0) {
    return mapPhonemeToCluster(clusters, wordPh, localPhIdx - 1);
  }
  return approxIdx;
}

/**
 * Build pausal (waqf) variant of a word's phonetic string (e.g. drop final short vowel,
 * convert final tanween-fatha to alif, drop trailing silent marks) so pausing to breathe
 * is not falsely penalized as a wrong word ending.
 */
function toPausalPhonemes(ph, wordText) {
  if (!ph) return ph;
  let p = ph;
  // Drop trailing short vowel on waqf
  if (p.length > 1 && HARAKAT.has(p[p.length - 1])) {
    p = p.slice(0, -1);
  }
  // Fathatan at waqf becomes long alif (عوض)
  if (/[ًࣰ]/.test(wordText) && p.endsWith("َن")) {
    p = p.slice(0, -1) + "اا";
  } else if (/[ٌࣱٍࣲ]/.test(wordText) && (p.endsWith("ُن") || p.endsWith("ِن"))) {
    p = p.slice(0, -2);
  }
  // Ta marbuta at waqf becomes ه
  if (wordText.replace(/[^\u0621-\u064A]/g, "").endsWith("ة") && p.endsWith("ت")) {
    p = p.slice(0, -1) + "ه";
  }
  return p;
}

/**
 * Core verification function.
 * @param {Array<{text: string, ph: string, waqf?: string, taqlil?: boolean, hasTanween?: boolean, hasShadda?: boolean}>} refWords
 * @param {{ text: string, chars: string[], probs: number[], times: number[] }} decoded
 * @param {Object} [opts]
 * @param {number} [opts.confidenceThreshold=0.70] - below this, flag as UNCERTAIN rather than error
 * @param {boolean} [opts.singleWord=false] - single-word repeat mode (prefer pausal form)
 */
export function verifyRecitation(refWords, decoded, opts = {}) {
  const confThr = opts.confidenceThreshold ?? 0.70;
  const lowWordThr = opts.lowWordThreshold ?? 0.55;
  const singleWord = !!opts.singleWord;

  const heard = decoded.text || "";
  const probs = decoded.probs || [];

  // Build concatenated expected phoneme string & per-word spans
  const spans = [];
  let expectedFull = "";
  for (let w = 0; w < refWords.length; w++) {
    const rawPh = singleWord && refWords[w].waqf
      ? refWords[w].waqf
      : (refWords[w].ph || "");
    const start = expectedFull.length;
    expectedFull += rawPh;
    spans.push([start, expectedFull.length]);
  }

  if (!expectedFull) {
    return { words: [], summary: { okCount: 0, errorCount: 0, uncertainCount: 0, missingCount: 0, accuracy: 0, avgConfidence: 0, heardFull: heard } };
  }

  // If almost nothing was heard at all
  if (heard.length < 2) {
    const words = refWords.map((rw, idx) => ({
      index: idx,
      text: rw.text,
      clusters: clusterArabicWord(rw.text),
      expectedPh: expectedFull.slice(spans[idx][0], spans[idx][1]),
      heardPh: "",
      status: "missing",
      confidence: 0,
      issues: [{ kind: "word_missing", severity: "error", msg: "لم يُسمع صوت واضح لهذه الكلمة" }],
      optionalNotes: [],
      badClusters: [],
      uncertainClusters: []
    }));
    return {
      words,
      summary: { okCount: 0, errorCount: 0, uncertainCount: 0, missingCount: refWords.length, accuracy: 0, avgConfidence: 0, heardFull: heard }
    };
  }

  const { ops } = alignPhonemes(expectedFull, heard);

  // Build boundary map b[i] = heard index corresponding to expected index i
  const b = new Int32Array(expectedFull.length + 1);
  for (const op of ops) {
    const di = op.i2 - op.i1;
    const dj = op.j2 - op.j1;
    for (let k = op.i1; k <= op.i2; k++) {
      b[k] = op.j1 + (di > 0 ? Math.round(((k - op.i1) * dj) / di) : 0);
    }
  }
  b[expectedFull.length] = heard.length;

  // Helper: get min/avg probability over heard range [j1, j2)
  const spanConfidence = (j1, j2) => {
    const lo = Math.max(0, Math.min(j1, probs.length - 1));
    const hi = Math.min(probs.length, Math.max(j2, lo + 1));
    if (probs.length === 0) return 0.5;
    let sum = 0, min = 1, cnt = 0;
    for (let j = lo; j < hi; j++) {
      const p = probs[j];
      sum += p;
      if (p < min) min = p;
      cnt++;
    }
    return cnt ? { avg: sum / cnt, min } : { avg: 0.5, min: 0.5 };
  };

  // Prepare per-word containers
  const results = refWords.map((rw, idx) => {
    const [a, z] = spans[idx];
    const expW = expectedFull.slice(a, z);
    const hStart = b[a], hEnd = b[z];
    const heardW = heard.slice(hStart, hEnd);
    const conf = hEnd > hStart ? spanConfidence(hStart, hEnd) : { avg: 0, min: 0 };
    return {
      index: idx,
      text: rw.text,
      clusters: clusterArabicWord(rw.text),
      expectedPh: expW,
      heardPh: heardW,
      status: "ok",
      confidence: Math.round(conf.avg * 100),
      _confAvg: conf.avg,
      _hasTaqlil: !!rw.taqlil || rw.text.includes("۪"),
      _pausalPh: rw.waqf || toPausalPhonemes(expW, rw.text),
      issues: [],
      optionalNotes: [],
      badClusters: new Set(),
      uncertainClusters: new Set()
    };
  });

  const wordAt = (i) => {
    for (let k = 0; k < spans.length; k++) {
      if (i >= spans[k][0] && i < spans[k][1]) return k;
    }
    return Math.max(0, spans.length - 1);
  };

  // Inspect each edit operation
  const onsetSkip = singleWord ? 0 : 1; // avoid false flag on breath-start clipped audio
  for (const op of ops) {
    if (op.tag === "equal") continue;

    const exp = expectedFull.slice(op.i1, op.i2);
    const got = heard.slice(op.j1, op.j2);
    const wIdx = wordAt(Math.min(op.i1, expectedFull.length - 1));
    const res = results[wIdx];
    const [wStart, wEnd] = spans[wIdx];
    const localIdx = Math.max(0, op.i1 - wStart);

    // 1. Skip leading/trailing silence artifacts outside passage
    if (op.tag === "insert" && (op.i1 === 0 || op.i1 === expectedFull.length)) continue;
    if (op.i1 < onsetSkip && op.tag === "delete" && exp.length === 1) continue;

    // 2. Skip harmless Warsh/Hafs hamza artifact documented in salam-warsh (naql/ibdal)
    if (op.tag === "insert" && /^ء[َُِ]?$/.test(got)) continue;

    // 3. Check if ONLY madd / ghunnah duration changed (e.g. اا vs اااا, نن vs ننن)
    const expCollapsed = collapseRuns(exp);
    const gotCollapsed = collapseRuns(got);
    if (expCollapsed === gotCollapsed) {
      // Optional madd/ghunnah duration remark (does NOT mark word as memorization error)
      if ([...exp].some(c => LONG_VOWELS.has(c))) {
        res.optionalNotes.push({
          kind: "madd_duration",
          msg: `ملاحظة مدّ اختيارية: طول المدّ يختلف قليلًا (${got.length} مقابل ${exp.length})`
        });
      }
      continue;
    }

    // Also skip pure tajweed-mark noise (qalqalah/ghunnah marker only) as optional note
    if (stripDurationMarks(exp) === stripDurationMarks(got)) {
      continue;
    }

    // 4. Valid waqf (pausal) check at word ending: if the entire word matches its pausal form closely, skip end-vowel deletion
    const atWordEnd = op.i2 >= wEnd - 1;
    if (atWordEnd && res._pausalPh && alignPhonemes(res._pausalPh, res.heardPh).distance <= 0.85) {
      continue;
    }

    // 5. Compute acoustic confidence on this differing span
    const cInfo = op.j2 > op.j1
      ? spanConfidence(op.j1, op.j2)
      : spanConfidence(Math.max(0, op.j1 - 1), Math.min(probs.length, op.j1 + 1));
    const isUncertain = cInfo.min < confThr || res._confAvg < lowWordThr;

    const clusterIdx = mapPhonemeToCluster(res.clusters, res.expectedPh, localIdx);
    const confPct = Math.round(cInfo.avg * 100);

    // 6. Special handling for Warsh taqlil words (known model limit: never false-error)
    if (res._hasTaqlil && [...exp].every(c => HARAKAT.has(c)) && [...got].every(c => HARAKAT.has(c))) {
      res.uncertainClusters.add(clusterIdx);
      res.issues.push({
        kind: "uncertain_taqlil",
        severity: "uncertain",
        cluster: clusterIdx,
        msg: `موضع تقليل في ورش — غير متأكد من الدقة الصوتية هنا (${confPct}%)`
      });
      continue;
    }

    // 7. Classify the exact error type
    let kind = "pronunciation";
    let msg = "";

    if (op.tag === "replace") {
      // Pure Haraka / Tashkeel substitution
      if (expCollapsed.length === 1 && gotCollapsed.length === 1 && HARAKAT.has(expCollapsed) && HARAKAT.has(gotCollapsed)) {
        kind = atWordEnd ? "ending_vowel" : "vowel";
        const where = atWordEnd ? "تشكيل آخر الكلمة" : "حركة خاطئة";
        msg = `${where}: سُمعت ${VOWEL_AR[gotCollapsed] || gotCollapsed} بدل ${VOWEL_AR[expCollapsed] || expCollapsed}`;
      } else if ([...exp].some(c => LONG_VOWELS.has(c)) && [...got].every(c => HARAKAT.has(c))) {
        kind = "madd_missing";
        msg = `المدّ غير ظاهر: قُصِر حرف المدّ (${expCollapsed})`;
      } else {
        kind = "letter_sub";
        const expClean = exp.replace(/[ڇں۾ؙۜ]/g, "");
        const gotClean = got.replace(/[ڇں۾ؙۜ]/g, "");
        msg = `إبدال في النطق: سُمع «${gotClean || got}» بدل «${expClean || exp}»`;
      }
    } else if (op.tag === "delete") {
      // Check missing Shadda (expected repeated consonant CC, heard single C)
      const prevChar = op.i1 > 0 ? expectedFull[op.i1 - 1] : "";
      const nextChar = op.i2 < expectedFull.length ? expectedFull[op.i2] : "";
      if (exp.length === 1 && CONSONANTS.has(exp) && (exp === prevChar || exp === nextChar)) {
        kind = "shadda";
        msg = `الشدّة (ـّ) على حرف «${exp}» غير ظاهرة بوضوح`;
      } else if (exp.length === 1 && HARAKAT.has(exp)) {
        // Single dropped vowel: if low confidence or word-end pause, skip or mark uncertain
        if (atWordEnd) continue;
        kind = "vowel_dropped";
        msg = `سقوط حركة ${VOWEL_AR[exp] || exp} (نُطق الحرف ساكنًا)`;
      } else if ([...exp].every(c => LONG_VOWELS.has(c))) {
        kind = "madd_missing";
        msg = `حرف مدّ محذوف (${expCollapsed})`;
      } else if (exp === "ن" && /[ًࣰٌࣱٍࣲ]/.test(res.text) && atWordEnd) {
        kind = "tanween";
        msg = `التنوين في آخر الكلمة غير ظاهر`;
      } else {
        kind = "letter_missing";
        msg = `حرف ناقص: «${exp.replace(/[ڇں۾ؙۜ]/g, "") || exp}»`;
      }
    } else if (op.tag === "insert") {
      if (got.length === 1 && HARAKAT.has(got)) {
        // Vowel inserted on a sakin letter -> sukoon error (only if confident)
        if (isUncertain) continue;
        kind = "sukoon_error";
        msg = `حركة زائدة (${VOWEL_AR[got] || got}) في موضع سكون`;
      } else if ([...got].every(c => LONG_VOWELS.has(c))) {
        if (got.length < 2) continue;
        kind = "madd_added";
        msg = `مدّ زائد في غير موضعه («${gotCollapsed}»)`;
      } else {
        kind = "letter_added";
        msg = `حرف أو صوت زائد: «${got.replace(/[ڇں۾ؙۜ]/g, "") || got}»`;
      }
    }

    if (isUncertain) {
      res.uncertainClusters.add(clusterIdx);
      res.issues.push({
        kind: "uncertain_" + kind,
        severity: "uncertain",
        cluster: clusterIdx,
        confidence: confPct,
        msg: `غير متأكد (${confPct}%): احتمال ${msg} — أعد القراءة للتثبّت`
      });
    } else {
      res.badClusters.add(clusterIdx);
      res.issues.push({
        kind,
        severity: "error",
        cluster: clusterIdx,
        confidence: confPct,
        msg
      });
    }
  }

  // Finalize word statuses (detect completely skipped words first)
  let okCount = 0, errorCount = 0, uncertainCount = 0, missingCount = 0;
  let totalConf = 0;

  for (const res of results) {
    const expCons = [...res.expectedPh].filter(isConsonant).length;
    const heardCons = [...res.heardPh].filter(isConsonant).length;

    if (res.expectedPh.length >= 2 && res.heardPh.length <= Math.floor(res.expectedPh.length / 4) && heardCons === 0 && expCons > 0) {
      res.status = "missing";
      res.issues = [{ kind: "word_missing", severity: "error", msg: "لم تُقرأ هذه الكلمة (كلمة ناقصة)" }];
      res.badClusters = new Set(res.clusters.map((_, i) => i));
      missingCount++;
    } else {
      const hasErr = res.issues.some(x => x.severity === "error");
      const hasUnc = res.issues.some(x => x.severity === "uncertain");
      if (hasErr) {
        res.status = "error";
        errorCount++;
      } else if (hasUnc || (res.confidence > 0 && res.confidence < Math.round(lowWordThr * 100))) {
        res.status = "uncertain";
        if (!hasUnc) {
          res.issues.push({
            kind: "low_confidence",
            severity: "uncertain",
            msg: `ثقة النموذج منخفضة (${res.confidence}%) — غير متأكد، أعد الكلمة للتثبّت`
          });
        }
        uncertainCount++;
      } else {
        res.status = "ok";
        okCount++;
      }
    }
    res.badClusters = [...res.badClusters];
    res.uncertainClusters = [...res.uncertainClusters];
    totalConf += res.confidence;
  }

  const judged = okCount + errorCount + missingCount;
  const accuracy = judged > 0 ? Math.round((100 * okCount) / judged) : (uncertainCount ? 100 : 0);
  const avgConfidence = results.length ? Math.round(totalConf / results.length) : 0;

  return {
    words: results,
    summary: {
      okCount,
      errorCount,
      uncertainCount,
      missingCount,
      accuracy,
      avgConfidence,
      heardFull: heard
    }
  };
}
