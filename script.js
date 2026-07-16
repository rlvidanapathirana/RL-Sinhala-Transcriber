/* ============================================================
   RL Sinhala Transcriber — script.js
   100% client-side speech-to-text using transformers.js
   (runs OpenAI Whisper models directly in the browser via
   WebGPU or WASM — no server, no API key, no upload).
   By V.P.R. Lakshan Vidanapathirana — lakshan.vercel.app
   ============================================================ */

import {
  pipeline,
  env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.2.4";

// Keep everything cached locally in the browser (IndexedDB) between visits.
env.allowLocalModels = false;
env.useBrowserCache = true;

/* ---------------- DOM refs ---------------- */
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const fileInfo = document.getElementById("fileInfo");
const fileNameEl = document.getElementById("fileName");
const fileMetaEl = document.getElementById("fileMeta");
const removeFileBtn = document.getElementById("removeFileBtn");
const audioPreview = document.getElementById("audioPreview");
const videoPreview = document.getElementById("videoPreview");

const transcribeBtn = document.getElementById("transcribeBtn");
const progressBlock = document.getElementById("progressBlock");
const progressLabel = document.getElementById("progressLabel");
const progressPct = document.getElementById("progressPct");
const progressFill = document.getElementById("progressFill");
const progressNote = document.getElementById("progressNote");

const transcriptOutput = document.getElementById("transcriptOutput");
const charCountEl = document.getElementById("charCount");
const wordCountEl = document.getElementById("wordCount");
const copyBtn = document.getElementById("copyBtn");
const downloadTxtBtn = document.getElementById("downloadTxtBtn");
const downloadSrtBtn = document.getElementById("downloadSrtBtn");
const clearOutputBtn = document.getElementById("clearOutputBtn");
const engineBadge = document.getElementById("engineBadge");
const toast = document.getElementById("toast");
const copyYearEl = document.getElementById("copyYear");

copyYearEl.textContent = new Date().getFullYear();

/* ---------------- state ---------------- */
let currentFile = null;
let currentFileURL = null;
let isVideo = false;
let transcriberPipeline = null;
let loadedModelSize = null;
let lastChunks = null; // for .srt export
let device = "wasm";

const MODEL_MAP = {
  tiny: "Xenova/whisper-tiny",
  base: "Xenova/whisper-base",
  small: "Xenova/whisper-small",
};

/* ---------------- engine / device detection ---------------- */
(async function detectEngine() {
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        device = "webgpu";
        engineBadge.textContent = "Engine: WebGPU ⚡";
        return;
      }
    }
  } catch (e) {
    /* fall through to wasm */
  }
  device = "wasm";
  engineBadge.textContent = "Engine: CPU (WASM)";
})();

/* ---------------- toast helper ---------------- */
let toastTimer = null;
function showToast(msg) {
  toast.textContent = msg;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 3200);
}

/* ---------------- file handling ---------------- */
function humanSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

function acceptFile(file) {
  if (!file) return;
  const okType = /audio|video/.test(file.type) ||
    /\.(mp3|mp4|wav|m4a|aac|ogg|webm|mov)$/i.test(file.name);
  if (!okType) {
    showToast("⚠ කරුණාකර audio හෝ video ෆයිල් එකක් තෝරන්න");
    return;
  }

  currentFile = file;
  isVideo = /video/.test(file.type) || /\.(mp4|webm|mov)$/i.test(file.name);

  if (currentFileURL) URL.revokeObjectURL(currentFileURL);
  currentFileURL = URL.createObjectURL(file);

  fileNameEl.textContent = file.name;
  fileMetaEl.textContent = `${humanSize(file.size)} · ${file.type || "unknown type"}`;
  fileInfo.hidden = false;

  if (isVideo) {
    videoPreview.src = currentFileURL;
    videoPreview.hidden = false;
    audioPreview.hidden = true;
    audioPreview.removeAttribute("src");
  } else {
    audioPreview.src = currentFileURL;
    audioPreview.hidden = false;
    videoPreview.hidden = true;
    videoPreview.removeAttribute("src");
  }

  transcribeBtn.disabled = false;
  dropzone.querySelector(".dz-title").textContent = "ෆයිල් එක තෝරාගෙන ඇත ✓ — වෙනස් කිරීමට නැවත click කරන්න";
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", (e) => acceptFile(e.target.files[0]));

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
  });
});
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  acceptFile(file);
});

removeFileBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  currentFile = null;
  fileInput.value = "";
  fileInfo.hidden = true;
  transcribeBtn.disabled = true;
  dropzone.querySelector(".dz-title").textContent = "ෆයිල් එක මෙතනට drag කරන්න, හෝ Browse කරන්න";
  if (currentFileURL) { URL.revokeObjectURL(currentFileURL); currentFileURL = null; }
});

/* ---------------- audio decode + resample to 16kHz mono ---------------- */
async function fileToMono16k(file) {
  const arrayBuffer = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const decodeCtx = new AudioCtx();
  const audioBuffer = await decodeCtx.decodeAudioData(arrayBuffer);
  decodeCtx.close();

  const targetRate = 16000;
  const offline = new OfflineAudioContext(
    1,
    Math.ceil(audioBuffer.duration * targetRate),
    targetRate
  );
  const source = offline.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(offline.destination);
  source.start(0);
  const rendered = await offline.startRendering();
  return {
    data: rendered.getChannelData(0),
    duration: audioBuffer.duration,
  };
}

/* ---------------- model loading ---------------- */
async function ensureModel(modelSize) {
  if (transcriberPipeline && loadedModelSize === modelSize) return transcriberPipeline;

  transcriberPipeline = null;
  progressBlock.hidden = false;
  progressLabel.textContent = `"${modelSize}" model download වෙමින්…`;
  progressNote.textContent = "පළමු වතාවේ පමණි — Hugging Face CDN එකෙන් download කර ඔබේ browser එකේ cache වේ.";
  setProgress(0);

  const fileProgress = new Map();

  const opts = {
    progress_callback: (p) => {
      if (p.status === "progress" && p.file) {
        fileProgress.set(p.file, p.progress || 0);
        const values = Array.from(fileProgress.values());
        const avg = values.reduce((a, b) => a + b, 0) / values.length;
        setProgress(avg);
      } else if (p.status === "done" && p.file) {
        fileProgress.set(p.file, 100);
      }
    },
  };

  if (device === "webgpu") opts.device = "webgpu";

  const pipe = await pipeline(
    "automatic-speech-recognition",
    MODEL_MAP[modelSize],
    opts
  );

  transcriberPipeline = pipe;
  loadedModelSize = modelSize;
  return pipe;
}

function setProgress(pct) {
  const clamped = Math.max(0, Math.min(100, pct));
  progressFill.style.width = clamped.toFixed(0) + "%";
  progressPct.textContent = clamped.toFixed(0) + "%";
}

/* ---------------- transcription ---------------- */
transcribeBtn.addEventListener("click", async () => {
  if (!currentFile) return;

  const modelSize = document.querySelector('input[name="modelSize"]:checked').value;

  transcribeBtn.disabled = true;
  copyBtn.disabled = true;
  downloadTxtBtn.disabled = true;
  downloadSrtBtn.disabled = true;
  clearOutputBtn.disabled = true;
  transcriptOutput.value = "";
  updateCounts();

  try {
    const pipe = await ensureModel(modelSize);

    progressLabel.textContent = "Audio decode වෙමින්…";
    progressNote.textContent = "";
    setProgress(0);
    const { data: audioData, duration } = await fileToMono16k(currentFile);

    progressLabel.textContent = "සිංහල පෙළට හරවමින්… (කාලය ගතවිය හැක)";
    progressNote.textContent = `කාලසීමාව: ~${Math.round(duration)} තත්පර`;
    setProgress(15);

    // Simulated progress climb while the model runs (transformers.js does not
    // emit granular progress during generation itself).
    let simulated = 15;
    const simTimer = setInterval(() => {
      simulated = Math.min(simulated + 2, 92);
      setProgress(simulated);
    }, 900);

    const output = await pipe(audioData, {
      language: "sinhala",
      task: "transcribe",
      chunk_length_s: 30,
      stride_length_s: 5,
      return_timestamps: true,
    });

    clearInterval(simTimer);
    setProgress(100);
    progressLabel.textContent = "සම්පූර්ණයි ✓";
    progressNote.textContent = "";

    const text = (output.text || "").trim();
    transcriptOutput.value = text;
    lastChunks = output.chunks || null;
    updateCounts();

    const hasText = text.length > 0;
    copyBtn.disabled = !hasText;
    downloadTxtBtn.disabled = !hasText;
    downloadSrtBtn.disabled = !(lastChunks && lastChunks.length);
    clearOutputBtn.disabled = !hasText;

    showToast(hasText ? "✓ Transcript එක සකස් විය" : "හඬක් හඳුනාගත නොහැකි විය");

    setTimeout(() => { progressBlock.hidden = true; }, 1500);
  } catch (err) {
    console.error(err);
    progressLabel.textContent = "දෝෂයක් ඇතිවිය";
    progressNote.textContent = String((err && err.message) || err);
    showToast("⚠ දෝෂයක් — console එක බලන්න");
  } finally {
    transcribeBtn.disabled = false;
  }
});

/* ---------------- counts ---------------- */
function updateCounts() {
  const text = transcriptOutput.value || "";
  const chars = text.length;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  charCountEl.textContent = `${chars} අකුරු`;
  wordCountEl.textContent = `${words} වචන`;
}
transcriptOutput.addEventListener("input", () => {
  updateCounts();
  const hasText = transcriptOutput.value.trim().length > 0;
  copyBtn.disabled = !hasText;
  downloadTxtBtn.disabled = !hasText;
  clearOutputBtn.disabled = !hasText;
});

/* ---------------- output actions ---------------- */
copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(transcriptOutput.value);
    showToast("Copy කළා ✓");
  } catch {
    transcriptOutput.select();
    document.execCommand("copy");
    showToast("Copy කළා ✓");
  }
});

function downloadBlob(content, filename, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

downloadTxtBtn.addEventListener("click", () => {
  const base = (currentFile && currentFile.name.replace(/\.[^.]+$/, "")) || "transcript";
  downloadBlob(transcriptOutput.value, `${base}.txt`, "text/plain;charset=utf-8");
  showToast("⬇ .txt බාගත විය");
});

function srtTimestamp(sec) {
  if (sec == null || Number.isNaN(sec)) sec = 0;
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  const ms = Math.round((sec - Math.floor(sec)) * 1000);
  const pad = (n, l = 2) => String(n).padStart(l, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)},${pad(ms, 3)}`;
}

downloadSrtBtn.addEventListener("click", () => {
  if (!lastChunks || !lastChunks.length) return;
  let srt = "";
  lastChunks.forEach((chunk, i) => {
    const [start, end] = chunk.timestamp || [0, 0];
    srt += `${i + 1}\n${srtTimestamp(start)} --> ${srtTimestamp(end ?? start + 2)}\n${(chunk.text || "").trim()}\n\n`;
  });
  const base = (currentFile && currentFile.name.replace(/\.[^.]+$/, "")) || "transcript";
  downloadBlob(srt, `${base}.srt`, "text/plain;charset=utf-8");
  showToast("⬇ .srt බාගත විය");
});

clearOutputBtn.addEventListener("click", () => {
  transcriptOutput.value = "";
  lastChunks = null;
  updateCounts();
  copyBtn.disabled = true;
  downloadTxtBtn.disabled = true;
  downloadSrtBtn.disabled = true;
  clearOutputBtn.disabled = true;
});
