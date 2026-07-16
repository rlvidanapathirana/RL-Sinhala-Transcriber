/* ============================================================
   RL Sinhala Transcriber — script.js
   Main-thread UI logic. All heavy AI work (model load +
   transcription) runs inside worker.js so the page and the
   rest of the computer never freeze. Audio is transcribed in
   sequential chunks, with the transcript updating live as each
   chunk finishes.
   By V.P.R. Lakshan Vidanapathirana — lakshan.vercel.app
   ============================================================ */

const MODEL_MAP = {
  tiny: "Xenova/whisper-tiny",
  base: "Xenova/whisper-base",
  small: "Xenova/whisper-small",
};
const CHUNK_SECONDS = 28; // per-chunk audio length sent to the model
const SAMPLE_RATE = 16000;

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

const localModelInput = document.getElementById("localModelInput");
const selectLocalModelBtn = document.getElementById("selectLocalModelBtn");
const localModelStatus = document.getElementById("localModelStatus");

copyYearEl.textContent = new Date().getFullYear();

/* ---------------- state ---------------- */
let currentFile = null;
let currentFileURL = null;
let isVideo = false;
let lastChunks = null; // for .srt export
let device = "wasm";
let usingLocalModel = false;

/* ---------------- worker setup ---------------- */
const worker = new Worker("worker.js", { type: "module" });

let modelReadyResolve = null;
let modelReadyReject = null;
let loadProgressCb = null;
const chunkResolvers = new Map();

worker.onmessage = (e) => {
  const msg = e.data || {};
  switch (msg.type) {
    case "load-progress":
      if (loadProgressCb) loadProgressCb(msg.data);
      break;
    case "model-ready":
      if (modelReadyResolve) { modelReadyResolve(); modelReadyResolve = null; modelReadyReject = null; }
      break;
    case "chunk-result": {
      const resolver = chunkResolvers.get(msg.chunkIndex);
      if (resolver) { resolver.resolve(msg); chunkResolvers.delete(msg.chunkIndex); }
      break;
    }
    case "local-files-ready":
      showToast(`✓ Local model files ${msg.count}ක් load කරගන්නා ලදී`);
      break;
    case "error": {
      if (msg.chunkIndex != null && chunkResolvers.has(msg.chunkIndex)) {
        chunkResolvers.get(msg.chunkIndex).reject(new Error(msg.message));
        chunkResolvers.delete(msg.chunkIndex);
      } else if (modelReadyReject) {
        modelReadyReject(new Error(msg.message));
        modelReadyResolve = null;
        modelReadyReject = null;
      } else {
        console.error(msg.message);
      }
      break;
    }
    default:
      break;
  }
};

function loadModelInWorker(modelSize, onProgress) {
  return new Promise((resolve, reject) => {
    modelReadyResolve = resolve;
    modelReadyReject = reject;
    loadProgressCb = onProgress;
    worker.postMessage({
      type: "load-model",
      modelSize,
      device,
      modelId: MODEL_MAP[modelSize],
    });
  });
}

function transcribeChunkInWorker(audio, chunkIndex, totalChunks, timeOffset) {
  return new Promise((resolve, reject) => {
    chunkResolvers.set(chunkIndex, { resolve, reject });
    // Transfer the underlying buffer — avoids copying large audio data.
    worker.postMessage(
      { type: "transcribe-chunk", audio, chunkIndex, totalChunks, timeOffset },
      [audio.buffer]
    );
  });
}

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

/* ---------------- local model folder selection ---------------- */
selectLocalModelBtn.addEventListener("click", () => localModelInput.click());

localModelInput.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  const relevant = files.filter((f) => /\.(onnx|json|txt)$/i.test(f.name));

  if (!relevant.length) {
    showToast("⚠ මෙම folder එකේ model files (.onnx/.json) හමු නොවුණි");
    return;
  }

  const payload = relevant.map((f) => ({
    relPath: f.webkitRelativePath || f.name,
    blob: f,
  }));

  worker.postMessage({ type: "set-local-files", files: payload });
  usingLocalModel = true;
  localModelStatus.innerHTML =
    `✓ ${relevant.length} files select කර ඇත — <strong>local mode active</strong> (cache/download skip වේ). ` +
    `<button type="button" class="link-btn" id="clearLocalModelBtn">Remote/cache mode වෙත මාරු වන්න</button>`;

  document.getElementById("clearLocalModelBtn").addEventListener("click", () => {
    worker.postMessage({ type: "clear-local-files" });
    usingLocalModel = false;
    localModelInput.value = "";
    localModelStatus.textContent = "";
    showToast("Remote/cache mode වෙත මාරු විය");
  });
});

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

/* ---------------- audio decode + resample to 16kHz mono (main thread) ---------------- */
async function fileToMono16k(file) {
  const arrayBuffer = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const decodeCtx = new AudioCtx();
  const audioBuffer = await decodeCtx.decodeAudioData(arrayBuffer);
  decodeCtx.close();

  const offline = new OfflineAudioContext(
    1,
    Math.ceil(audioBuffer.duration * SAMPLE_RATE),
    SAMPLE_RATE
  );
  const source = offline.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(offline.destination);
  source.start(0);
  const rendered = await offline.startRendering();
  return { data: rendered.getChannelData(0), duration: audioBuffer.duration };
}

function splitAudio(float32, chunkSeconds) {
  const chunkSize = chunkSeconds * SAMPLE_RATE;
  const chunks = [];
  for (let start = 0; start < float32.length; start += chunkSize) {
    const end = Math.min(start + chunkSize, float32.length);
    // .slice() copies — each chunk becomes an independent transferable buffer.
    chunks.push({ data: float32.slice(start, end), timeOffset: start / SAMPLE_RATE });
  }
  return chunks.length ? chunks : [{ data: float32, timeOffset: 0 }];
}

function setProgress(pct) {
  const clamped = Math.max(0, Math.min(100, pct));
  progressFill.style.width = clamped.toFixed(0) + "%";
  progressPct.textContent = clamped.toFixed(0) + "%";
}

/* ---------------- transcription flow ---------------- */
transcribeBtn.addEventListener("click", async () => {
  if (!currentFile) return;

  const modelSize = document.querySelector('input[name="modelSize"]:checked').value;

  transcribeBtn.disabled = true;
  copyBtn.disabled = true;
  downloadTxtBtn.disabled = true;
  downloadSrtBtn.disabled = true;
  clearOutputBtn.disabled = true;
  transcriptOutput.value = "";
  lastChunks = null;
  updateCounts();
  progressBlock.hidden = false;

  try {
    // 1) Load model (in worker — page stays responsive)
    progressLabel.textContent = usingLocalModel
      ? `"${modelSize}" model එක ඔබේ folder එකෙන් load වෙමින්…`
      : `"${modelSize}" model download/load වෙමින්…`;
    progressNote.textContent = usingLocalModel
      ? "Local mode — network download කිසිවක් සිදු නොවේ."
      : "පළමු වතාවේ පමණි — ඊළඟට browser cache එකෙන් ඉක්මනින් load වේ.";
    setProgress(0);

    const fileProgress = new Map();
    await loadModelInWorker(modelSize, (p) => {
      if (p.status === "progress" && p.file) {
        fileProgress.set(p.file, p.progress || 0);
        const values = Array.from(fileProgress.values());
        const avg = values.reduce((a, b) => a + b, 0) / values.length;
        setProgress(avg);
      }
    });

    // 2) Decode + resample audio on main thread (fast, then handed off)
    progressLabel.textContent = "Audio decode වෙමින්…";
    progressNote.textContent = "";
    setProgress(0);
    const { data: audioData, duration } = await fileToMono16k(currentFile);

    // 3) Split into chunks and transcribe sequentially in the worker,
    //    streaming each chunk's text into the transcript as it lands.
    const chunks = splitAudio(audioData, CHUNK_SECONDS);
    let combinedText = "";
    const combinedChunks = [];

    for (let i = 0; i < chunks.length; i++) {
      progressLabel.textContent = `සිංහල පෙළට හරවමින්… (කොටස ${i + 1}/${chunks.length})`;
      progressNote.textContent = `මුළු කාලසීමාව: ~${Math.round(duration)} තත්පර`;

      const result = await transcribeChunkInWorker(chunks[i].data, i, chunks.length, chunks[i].timeOffset);

      const pieceText = (result.text || "").trim();
      if (pieceText) {
        combinedText += (combinedText ? " " : "") + pieceText;
        transcriptOutput.value = combinedText;
        updateCounts();
        copyBtn.disabled = false;
        downloadTxtBtn.disabled = false;
        clearOutputBtn.disabled = false;
      }

      (result.chunks || []).forEach((c) => {
        const [s, en] = c.timestamp || [0, 0];
        combinedChunks.push({
          text: c.text || "",
          timestamp: [(s ?? 0) + result.timeOffset, (en ?? s ?? 0) + result.timeOffset],
        });
      });
      lastChunks = combinedChunks;
      downloadSrtBtn.disabled = !(lastChunks && lastChunks.length);

      setProgress(((i + 1) / chunks.length) * 100);
    }

    progressLabel.textContent = "සම්පූර්ණයි ✓";
    progressNote.textContent = "";
    showToast(combinedText ? "✓ Transcript එක සම්පූර්ණයි" : "හඬක් හඳුනාගත නොහැකි විය");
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
