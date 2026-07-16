# RL Sinhala Transcriber

Sri Lanka's own in-browser Sinhala audio/video → text transcription tool.
Upload an MP3, MP4, WAV, M4A, OGG or WEBM file and get a Sinhala transcript —
powered by OpenAI's **Whisper** speech-recognition model, running entirely
inside the visitor's browser via [transformers.js](https://github.com/huggingface/transformers.js)
(WebGPU when available, WASM/CPU otherwise).

**No server. No API key. No file ever leaves the user's device.**

## Features

- 🎙️ Drag-and-drop or click-to-browse upload for audio/video files
- 🧠 Three Whisper model sizes (Tiny / Base / Small) — trade off speed vs. accuracy
- ⚡ Automatic WebGPU acceleration with WASM/CPU fallback
- 📝 Editable transcript output with live character/word count
- 📋 Copy to clipboard
- ⬇️ Download as `.txt`
- 🎬 Download as `.srt` (subtitles with timestamps) — great for video creators
- 🌙 Dark, professional "Night Tea Estate" theme
- 📱 Fully responsive

## How it works

The page loads [`@huggingface/transformers`](https://www.npmjs.com/package/@huggingface/transformers)
from a CDN and runs the `automatic-speech-recognition` pipeline with a
Whisper model, forcing `language: "sinhala"`. The uploaded file's audio track
is decoded and resampled to 16kHz mono in-browser using the Web Audio API
before being passed to the model — nothing is uploaded anywhere.

The first time a visitor uses a given model size, their browser downloads
the model weights from the Hugging Face CDN and caches them (IndexedDB), so
subsequent visits are fast.

## Hosting on GitHub Pages

This is a static site — no build step required.

1. Push `index.html`, `style.css`, and `script.js` to a GitHub repository.
2. Go to **Settings → Pages**.
3. Under **Source**, choose the branch (usually `main`) and root folder `/`.
4. Save — GitHub will give you a URL like
   `https://<username>.github.io/<repo-name>/`.

That's it. No Node build, no server, no environment variables.

## Notes on accuracy

Whisper's Sinhala support is decent but not perfect, especially with the
smaller/faster models. For best results:

- Use the **Small** model (the default/recommended option).
- Use a recording with minimal background noise.
- Shorter, clearer speech transcribes more reliably than long noisy audio.

## Credits

Developed by **V.P.R. Lakshan Vidanapathirana** — [lakshan.vercel.app](https://lakshan.vercel.app)
