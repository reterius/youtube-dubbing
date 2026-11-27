# youtube-dubbing

**In one sentence:** This project takes a **Turkish YouTube video** and builds an **English dubbed audio track** that follows the same timing — mostly on your own Linux server, without paying for APIs (unless you choose ElevenLabs).

This README is written so someone new to the project can follow **what** happens, **why**, and **which commands** to run.

---

## Table of contents

1. [Plain-language overview](#1-plain-language-overview)
2. [Words you will see (glossary)](#2-words-you-will-see-glossary)
3. [The two steps (most important)](#3-the-two-steps-most-important)
4. [How we fit English into each time slot](#4-how-we-fit-english-into-each-time-slot)
5. [XTTS vs ElevenLabs vs OpenVoice](#5-xtts-vs-elevenlabs-vs-openvoice)
6. [What you need (computer / server)](#6-what-you-need-computer--server)
7. [Install from zero](#7-install-from-zero)
8. [Run commands (copy-paste)](#8-run-commands-copy-paste)
9. [Understanding `translated_segments.json`](#9-understanding-translated_segmentsjson)
10. [Workspace files after each step](#10-workspace-files-after-each-step)
11. [Reference voice (what / why / how)](#11-reference-voice-what--why--how)
12. [If YouTube blocks your server](#12-if-youtube-blocks-your-server)
13. [Publishing on YouTube](#13-publishing-on-youtube)
14. [Problems & fixes](#14-problems--fixes)
15. [Project files map](#15-project-files-map)
16. [License & ethics](#16-license--ethics)

---

## 1. Plain-language overview

Imagine a Turkish video. Under the video, YouTube often has **Turkish subtitles** (captions). Those captions tell us **what was said** and **when**.

This tool:

1. Reads those Turkish captions (if they do not exist, it **stops** — it does not invent speech with Whisper).
2. Groups short caption pieces into normal sentences.
3. Translates each sentence to English **on your machine** (model name: NLLB).
4. Speaks each English sentence with a voice that tries to sound like the original speaker (using a short sample cut from the same video).
5. Places every spoken piece back on the **same timeline**, so English starts roughly when Turkish did.
6. Gives you one file: `output_en.mp3` (and `.wav`) — ready to upload as an English audio track.

**We do not aim for perfect lip-sync.** We aim for: English finishes before the next sentence starts, and the voice feels consistent.

**Default path is free** (your electricity / server only). **ElevenLabs is optional and paid.**

---

## 2. Words you will see (glossary)

| Word | Simple meaning |
|------|----------------|
| **VPS / server** | A remote Linux computer you rent (or your own PC with Ubuntu). |
| **Terminal / shell** | Text window where you type commands. |
| **Clone** | Download this project’s code with `git clone`. |
| **venv** | A private Python “bubble” so packages do not break the rest of the system. |
| **ffmpeg** | Free tool that converts and edits audio/video. |
| **Transcript / captions** | Subtitle text YouTube already has for the video. |
| **Segment** | One sentence (or sentence-like block) with a start time and end time. |
| **TTS** | Text-to-speech: turn written English into audio. |
| **Voice clone** | Make TTS sound like a specific person using a short sample of their voice. |
| **Reference voice** | That short sample file: `reference_voice.wav`. |
| **NLLB** | Local translation model (Turkish → English). |
| **XTTS** | Local free TTS + voice clone (Coqui). |
| **ElevenLabs** | Online paid TTS + voice clone (usually better quality). |
| **Qwen (rewrite LLM)** | Small local AI that **rewrites** English shorter when timing is too tight. |
| **Fit-loop** | “Speak → measure length → if too long, speed up or shorten text → speak again.” |
| **available_window** | How many **seconds** of English audio are allowed for that segment. |
| **max_word_budget** | Rough guess: “about this many English words should fit in that window.” |
| **atempo** | ffmpeg speed-up (we allow up to **1.25×**, so speech can be a bit faster but not crazy). |
| **Assemble** | Glue all small audio pieces onto one long silent track at the right times. |
| **JSON** | A text file of structured data. Here: `translated_segments.json` lists every sentence. |

---

## 3. The two steps (most important)

We split work into **two commands** on purpose.

### Why two steps?

- After Step 1 you can **open the English text**, fix bad translations, then run TTS.
- TTS (especially ElevenLabs) costs **time** and sometimes **money**. Do not regenerate voice until the text looks OK.
- Step 1 is “paperwork.” Step 2 is “recording studio.”

```text
  YouTube Turkish video
           │
           ▼
   ┌───────────────────┐
   │  STEP 1: Prepare  │  → translated_segments.json  (text + times)
   └───────────────────┘
           │
           │  (you may edit the JSON)
           ▼
   ┌───────────────────┐
   │  STEP 2: Dub      │  → output_en.mp3 / .wav
   └───────────────────┘
```

---

### Step 1 — Prepare (`--prepare-only`)

**Goal:** Build a file that lists every Turkish line, its English translation, and timing. **No speaking yet.**

| # | What happens | Everyday explanation | Output |
|---|----------------|----------------------|--------|
| 1 | Transcript check | “Does this video have Turkish subtitles?” If **no** → stop with `SKIPPED_NO_TRANSCRIPT`. | — |
| 2 | Download audio | Save the video’s sound as `raw_audio.wav` (the clock we align to). | `raw_audio.wav` |
| 3 | Merge captions | YouTube cues are often 1–2 seconds. We merge them into readable sentences. | `merged_segments.json` |
| 4 | Timing math | For each sentence compute how long English **may** last before the next sentence. | `available_window`, `max_word_budget` |
| 5 | Reference voice | Cut ~16–22 seconds of clean speech from the same video (“this is what the speaker sounds like”). | `reference_voice.wav` |
| 6 | Translate (NLLB) | Local model turns Turkish → English. Then we **remove the model from memory** so RAM is free for later. | `translated_segments.json` |

**Important about length in Step 1**

- We try to keep **full meaning** in English.
- We do **not** cut a sentence in the middle just to hit a word count (that created broken lines like “how are you.”).
- So English may have **more words** than `max_word_budget`. That is OK for now. Step 2 will deal with real audio length.

**Command:**

```bash
python main.py \
  --prepare-only \
  --keep-reference \
  --url "https://www.youtube.com/watch?v=VIDEO_ID"
```

`--keep-reference` = “if I already have a custom `reference_voice.wav`, do not delete it.”

After this, open:

`workspace/VIDEO_ID/translated_segments.json`

You can edit the `"text_en"` fields by hand if you want better English.

---

### Step 2 — Dub (`--from-translated`)

**Goal:** Turn each English line into audio, make sure it fits the time slot, then merge everything into one file.

| # | What happens | Everyday explanation |
|---|----------------|----------------------|
| 1 | Read JSON | Use the text you prepared (or edited). |
| 2 | Clear old audio | Delete previous chunks/outputs so we do not mix old and new. |
| 3 | Load TTS | Start **XTTS** (free) or **ElevenLabs** (paid) or OpenVoice. |
| 4 | Fit-loop per sentence | Speak → check length → if too long, speed up a little or shorten/rewrite text → speak again. |
| 5 | Update JSON if text changed | Save the final spoken English (`text_en`), keep the old one as `text_en_original`. |
| 6 | Free RAM | Unload TTS (and Qwen if it was used). |
| 7 | Assemble | Put each small clip at the correct `start_sec` on a long silent track. |

**Command (free XTTS):**

```bash
python main.py \
  --from-translated \
  --tts xtts \
  --keep-reference \
  --url "https://www.youtube.com/watch?v=VIDEO_ID"
```

**Results:**

- `workspace/VIDEO_ID/output_en.wav`
- `workspace/VIDEO_ID/output_en.mp3`
- Possibly updated `translated_segments.json`

---

## 4. How we fit English into each time slot

### The problem (simple)

Turkish said something in a time slot. English translation may be **longer to speak**.  
If we ignore that, English will overlap the next sentence.

So for each segment we have a **time box**: `available_window` (seconds).

Example: window = **4.0 seconds**. English audio must be ≤ 4.0s (ideally).

### What we try, in order (fit-loop)

Think of it as a checklist the computer repeats (up to a few times):

1. **Speak** the current English with TTS. Measure how many seconds the file is.
2. **If it fits** the window → keep it. Done.
3. **If it is only a little too long** (at most 25% longer) → speed it up with ffmpeg `atempo` (max **1.25×**). Done.  
   We do **not** chop the middle of a word.
4. **If it is still much too long** → change the **text**, then speak again:
   - First: **safe shorten** (remove fillers like “really/very”, drop a leading “And”, etc.) — only if the sentence stays complete.
   - If that would break meaning (e.g. cut a question into “how are you.”) → ask **Qwen** to **rewrite** a shorter complete sentence that keeps the meaning, using the word budget from the window.
5. If nothing works → apply max speed-up and log `STILL_OVER` (assembler may still hard-limit the end as a last resort).

```text
Speak English
    │
    ├─ short enough? ──────────────► keep
    ├─ a bit long (≤ 1.25×)? ──────► speed up
    └─ way too long?
           ├─ shorten safely ──────► speak again
           └─ rewrite with Qwen ───► speak again
                  └─ still fail ───► max speed + warning
```

### Word budget vs real audio

- `max_word_budget` ≈ `available_window × 2.4` → “about how many words a person might say in that time.”
- It is a **hint**, not a guarantee. Two words can still produce a long audio file; many words can still fit.
- In Step 2 the **real measurement** is: length of the WAV vs `available_window`.

### Qwen rewrite (optional helper)

- Small local chat model (default folder: `models/qwen2.5-1.5b-instruct`).
- Used only when safe shorten is not enough.
- If you did not download it, the project still works; it just cannot rewrite and will rely more on shorten + speed-up.
- Disable with `REWRITE_LLM=0`.

---

## 5. XTTS vs ElevenLabs vs OpenVoice

All three only change **who speaks**. The timing fit-loop and final assemble are the same.

### XTTS (default — free, on your server)

**What it is:** An open-source voice model (Coqui XTTS-v2). You give it English text + a short sample of the speaker (`reference_voice.wav`). It tries to speak in a similar voice **on your CPU**.

| | |
|--|--|
| **Cost** | Free (your server) |
| **Privacy** | Audio/text stay on your machine |
| **Quality** | OK for testing and many demos; usually less natural than ElevenLabs |
| **Speed** | Slow on CPU; first run downloads a big model |
| **Use when** | Learning the pipeline, iterating text/timing, open-source / no budget |

Needs: `export COQUI_TOS_AGREED=1` (accept Coqui’s terms).

### ElevenLabs (optional — paid, in the cloud)

**What it is:** A commercial online service. It also clones a voice from your reference sample, then speaks English. In practice the voice often sounds **closer** to the original speaker and more natural.

| | |
|--|--|
| **Cost** | Paid (character quota). **Every fit retry speaks again and spends more quota.** |
| **Privacy** | Text/audio go to ElevenLabs’ servers |
| **Quality** | Usually best in this project |
| **Use when** | Final publish quality, **after** Step 1 JSON looks good |

Setup: put `ELEVENLABS_API_KEY=...` in `.env` (never commit `.env`). Run with `--tts elevenlabs`.

**Rule of thumb:** Debug with **XTTS**. When happy, optionally re-run Step 2 with **ElevenLabs**.

### OpenVoice + MeloTTS (optional — free, local, advanced)

Another local stack: MeloTTS speaks, OpenVoice shifts the “color” of the voice toward the reference. Needs a **second** Python environment so it does not break XTTS. See install script `scripts/setup_openvoice.sh`. Most beginners can ignore this and use XTTS.

### Quick chooser

| I want… | Use |
|---------|-----|
| Free tests, understand the system | **XTTS** |
| Best voice for YouTube upload | **ElevenLabs** (after text is ready) |
| Extra local experiment | **OpenVoice** |

---

## 6. What you need (computer / server)

### Hardware (recommended)

| Thing | Suggestion | Why |
|-------|------------|-----|
| CPU | 4+ cores | Models run on CPU |
| RAM | 8 GB+ | Translation and TTS are heavy |
| Swap | +4 GB if you only have 8 GB RAM | Prevents “out of memory” kills |
| Disk | 15–25 GB free | Models + audio caches |
| GPU | Not required | Instructions are CPU-based |

### Software basics

- Linux (Ubuntu 20.04/22.04 style is fine)
- Python 3.10+
- `ffmpeg` (audio tool)
- Internet for first downloads (YouTube + model files)

### Models that get downloaded

| Role | Name | Rough size |
|------|------|------------|
| Translate | NLLB 600M | ~1–2 GB |
| Speak (XTTS) | Coqui XTTS-v2 | several GB |
| Rewrite (optional) | Qwen2.5-1.5B-Instruct | ~3 GB |

Read each model’s own license before commercial use.

---

## 7. Install from zero

Replace `/opt/youtube-dubbing` with any folder you like. Replace `<YOUR_REPO_URL>` with your GitHub URL.

### 7.1 Get the code

```bash
sudo mkdir -p /opt/youtube-dubbing
sudo chown "$USER":"$USER" /opt/youtube-dubbing
git clone <YOUR_REPO_URL> /opt/youtube-dubbing
cd /opt/youtube-dubbing
```

### 7.2 Install system tools (Ubuntu / Debian)

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg python3-venv python3-pip python3-dev \
  build-essential libsndfile1 git curl
```

### 7.3 Add swap (recommended on 8 GB RAM)

```bash
# skip if you already have swap: run  free -h  and look at "Swap"
sudo fallocate -l 4G /swapfile-ytdub
sudo chmod 600 /swapfile-ytdub
sudo mkswap /swapfile-ytdub
sudo swapon /swapfile-ytdub
echo '/swapfile-ytdub none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

Helper that does packages + swap + venv (code must already be in `APP_DIR`):

```bash
sudo APP_DIR=/opt/youtube-dubbing bash scripts/setup_vps.sh
```

### 7.4 Python environment + libraries

**Order matters:** install CPU PyTorch first, then the rest.

```bash
cd /opt/youtube-dubbing
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools

pip install torch==2.6.0+cpu torchaudio==2.6.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

### 7.5 Config file

```bash
cp .env.example .env
# Edit .env only if you use ElevenLabs
export COQUI_TOS_AGREED=1
```

Useful settings:

| Variable | Default | Meaning |
|----------|---------|---------|
| `COQUI_TOS_AGREED` | set to `1` | Required for XTTS |
| `TTS_BACKEND` | `xtts` | `xtts`, `elevenlabs`, or `openvoice` |
| `REWRITE_LLM` | `1` | `0` = never use Qwen rewrite |
| `REWRITE_MODEL_DIR` | `models/qwen2.5-1.5b-instruct` | Where Qwen files live |
| `ELEVENLABS_API_KEY` | empty | Only for paid ElevenLabs |

### 7.6 (Recommended) Download Qwen rewrite model

```bash
cd /opt/youtube-dubbing
source .venv/bin/activate
pip install 'huggingface-hub<1.0'
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir models/qwen2.5-1.5b-instruct
```

NLLB and XTTS usually download automatically the first time you need them.

### 7.7 Quick check

```bash
cd /opt/youtube-dubbing
source .venv/bin/activate
export COQUI_TOS_AGREED=1
python - <<'PY'
from src.config import bootstrap_env, ensure_ffmpeg
bootstrap_env()
print("ffmpeg:", ensure_ffmpeg())
print("setup ok")
PY
```

---

## 8. Run commands (copy-paste)

Always:

```bash
cd /opt/youtube-dubbing
source .venv/bin/activate
export COQUI_TOS_AGREED=1
```

### A) Normal path (recommended)

**Step 1 — text only:**

```bash
python main.py \
  --prepare-only \
  --keep-reference \
  --url "https://www.youtube.com/watch?v=VIDEO_ID"
```

**Optional:** edit `workspace/VIDEO_ID/translated_segments.json`

**Step 2 — speak with free XTTS:**

```bash
python main.py \
  --from-translated \
  --tts xtts \
  --keep-reference \
  --url "https://www.youtube.com/watch?v=VIDEO_ID"
```

**Step 2 alternative — paid ElevenLabs (quota!):**

```bash
python main.py \
  --from-translated \
  --tts elevenlabs \
  --keep-reference \
  --url "https://www.youtube.com/watch?v=VIDEO_ID"
```

### B) Everything in one go

```bash
python main.py --url "https://www.youtube.com/watch?v=VIDEO_ID" --tts xtts
```

### C) Short test (first minutes / few sentences)

```bash
python main.py --url "VIDEO_ID" --prepare-only --max-segments 5 --keep-reference
python main.py --url "VIDEO_ID" --from-translated --tts xtts --keep-reference

# or only cues that start before second 40
python main.py --url "VIDEO_ID" --prepare-only --max-duration-sec 40 --keep-reference
```

### D) Keep running if SSH disconnects (`nohup`)

```bash
cd /opt/youtube-dubbing
mkdir -p logs

nohup env COQUI_TOS_AGREED=1 .venv/bin/python -u main.py \
  --prepare-only --keep-reference \
  --url "https://www.youtube.com/watch?v=VIDEO_ID" \
  > logs/prepare_VIDEO_ID.log 2>&1 &
echo "PID=$!"
tail -f logs/prepare_VIDEO_ID.log
# Ctrl+C only stops the log view; the job keeps running
```

Then after prepare finishes:

```bash
nohup env COQUI_TOS_AGREED=1 TTS_BACKEND=xtts .venv/bin/python -u main.py \
  --from-translated --tts xtts --keep-reference \
  --url "https://www.youtube.com/watch?v=VIDEO_ID" \
  > logs/xtts_VIDEO_ID.log 2>&1 &
echo "PID=$!"
tail -f logs/xtts_VIDEO_ID.log
```

### Flags (cheat sheet)

| Flag | Meaning |
|------|---------|
| `--url` | YouTube link or 11-character video id (**required**) |
| `--prepare-only` | Stop after JSON (Step 1) |
| `--from-translated` | Only TTS + assemble (Step 2) |
| `--tts xtts\|elevenlabs\|openvoice` | Who speaks |
| `--keep-reference` | Keep your `reference_voice*.wav` |
| `--force` | Redo prepare caches more aggressively |
| `--max-segments N` | Only first N sentences |
| `--max-duration-sec T` | Only sentences starting before second T |

Do not combine `--prepare-only` and `--from-translated` in one command.

---

## 9. Understanding `translated_segments.json`

Each item is one sentence block. Example meaning:

```json
{
  "id": 51,
  "text": "Turkish sentence here",
  "start_sec": 292.494,
  "end_sec": 299.794,
  "duration_sec": 7.3,
  "available_window": 4.06,
  "max_word_budget": 10,
  "text_en": "English sentence here",
  "word_count_en": 14,
  "tts_duration_sec": 4.032
}
```

| Field | Plain meaning |
|-------|----------------|
| `text` | Original Turkish |
| `text_en` | English that was / will be spoken |
| `start_sec` | Where this line starts in the video (e.g. 292.5 s ≈ **4:52**) |
| `end_sec` | Where the original Turkish cue ended |
| `duration_sec` | How long the Turkish speech span was |
| `available_window` | Max seconds English audio may take |
| `max_word_budget` | Rough max English words for planning |
| `word_count_en` | How many words `text_en` currently has |
| `tts_duration_sec` | How long the spoken file actually was (after Step 2) |
| `text_en_original` | English before fit-loop changed it (Step 2 only, if text changed) |
| `fit_shortened` / `fit_rewritten` | Flags that Step 2 changed the text |
| `tts_backend` | Which engine spoke (`xtts`, `elevenlabs`, …) — after Step 2 |

---

## 10. Workspace files after each step

Everything for one video lives under:

```text
workspace/<video_id>/
```

`<video_id>` is the YouTube id (example: `w0sdcrX_rck`).

### After Step 1 (`--prepare-only`)

These files should exist (TTS chunks / final mix usually **not** yet, or were deleted so prepare can rebuild cleanly):

```text
workspace/<video_id>/
  raw_transcript.json
  raw_audio.wav
  merged_segments.json
  reference_voice.wav          (+ optional reference_voice_b.wav)
  translated_segments.json
  chunks/                      (empty or cleared)
```

| File | What it is | What it is used for |
|------|------------|---------------------|
| `raw_transcript.json` | Raw Turkish caption pieces from YouTube (short cues). | Source for merging; also used when picking a good reference-voice window. |
| `raw_audio.wav` | Full original video audio (timeline length). | Cut reference voice from it; final assemble uses the **same length** as this clock. |
| `merged_segments.json` | Turkish sentences after merge + timing fields (`available_window`, `max_word_budget`, …). | Input to the translator; defines the time boxes. |
| `reference_voice.wav` | Short clean clip of the speaker (~16–22 s). | Voice clone sample for XTTS / ElevenLabs / OpenVoice. See [§11](#11-reference-voice-what--why--how). |
| `reference_voice_b.wav` | Optional second reference (if you created one). | Extra / alternate clone sample; kept if you use `--keep-reference`. |
| `translated_segments.json` | Merged rows **plus** English `text_en` (and `word_count_en`). | The script you edit; Step 2 reads this to speak. |

You can open `translated_segments.json` and fix English **before** Step 2.

### After Step 2 (`--from-translated`)

Step 2 **deletes old** `chunk*.wav` and `output_en.*`, then recreates:

```text
workspace/<video_id>/
  … (all Step 1 files still there) …
  translated_segments.json     # may now include tts_duration_sec / fit_* updates
  chunks/
    chunk_0000.wav
    chunk_0001.wav
    …
    chunk_raw_0000.wav         # temporary / intermediate TTS (may remain)
  output_en.wav
  output_en.mp3
```

| File | What it is | What it is used for |
|------|------------|---------------------|
| `chunks/chunk_XXXX.wav` | Final spoken English for segment id `XXXX` (after fit / atempo). | Building blocks for the full mix. |
| `chunks/chunk_raw_XXXX.wav` | Raw TTS output before final fit trim/speed (implementation detail). | Intermediate; safe to ignore unless debugging. |
| `output_en.wav` | Full-length English dub (WAV). | High-quality archive / upload. |
| `output_en.mp3` | Same mix as MP3. | Smaller file for listening or YouTube Languages upload. |
| `translated_segments.json` (updated) | Same sentences; if fit changed a line you also see `text_en_original`, `fit_shortened`, `fit_rewritten`, `tts_duration_sec`, `tts_backend`. | Audit what was actually spoken. |

### How the pieces connect (picture)

```text
raw_transcript.json  ──►  merged_segments.json  ──►  translated_segments.json
raw_audio.wav        ──►  reference_voice.wav  ──────────────────┐
                                                                  │
translated_segments.json + reference_voice.wav                    │
         │                                                        │
         ▼                                                        │
   TTS fit-loop  ──►  chunks/chunk_XXXX.wav  ◄────────────────────┘
         │
         ▼
   assemble using start_sec on a silent track
   the length of raw_audio.wav
         │
         ▼
   output_en.wav / output_en.mp3
```

### What you usually copy off the server

| Want | Take these |
|------|------------|
| Listen / upload EN dub | `output_en.mp3` (or `.wav`) |
| Inspect / edit text | `translated_segments.json` |
| Re-run TTS later with same voice sample | keep `reference_voice.wav` (+ use `--keep-reference`) |
| Full debug | whole `workspace/<video_id>/` folder |

---

## 11. Reference voice (what / why / how)

### What is it?

**Reference voice** = a short audio sample of the original speaker.  
File name: `workspace/<video_id>/reference_voice.wav`

Voice-clone TTS (XTTS, ElevenLabs Instant Voice, OpenVoice) needs an example of “what this person sounds like.” Without it, the model cannot match the speaker.

### Why do we need it?

| Without reference | With reference |
|-------------------|----------------|
| Generic stock English voice | English that tries to sound like **this** YouTuber |

We cut the sample **from the same video** so you do not need a separate studio recording.

### How is it created? (Step 1)

Roughly:

1. Skip the first ~10 seconds (intros / music / logos often live there).
2. Look at the transcript for a stretch with denser, usable speech.
3. Export about **16–22 seconds** of mono audio at 22050 Hz.
4. Light cleanup with ffmpeg (e.g. silence trim / filters) so the clone sample is cleaner.

Result: `reference_voice.wav`.

### `--keep-reference` (important)

| Flag | Behavior |
|------|----------|
| **With** `--keep-reference` | Do **not** delete/rebuild `reference_voice*.wav`. Use your existing sample (including a hand-edited or denoised one). |
| **Without** | Prepare may regenerate the reference from the video again. |

If you spent time improving the reference (denoise, pick a better take), **always** pass `--keep-reference` on later prepare/dub runs.

### Optional `reference_voice_b.wav`

Some workflows keep a second sample (`_b`) for experiments. The main path uses `reference_voice.wav`. If both exist and you use `--keep-reference`, both are left alone.

### Tips for beginners

- Listen to `reference_voice.wav` once: it should be **clear speech**, not loud music.
- Bad reference → bad clone, even if English text is perfect.
- Improving the reference often helps more than switching TTS engines for “sounds wrong.”

---

## 12. If YouTube blocks your server

Some VPS IPs cannot download YouTube captions/audio.

1. On a normal PC/WSL that **can** open YouTube, run:

```bash
bash scripts/fetch_local_sync_vps.sh "https://www.youtube.com/watch?v=VIDEO_ID"
```

2. Or copy these files into the server’s `workspace/VIDEO_ID/`:

- `raw_transcript.json`, `raw_audio.wav`, `merged_segments.json`, `reference_voice.wav`

3. On the server continue with Step 1 / Step 2 as usual (`--keep-reference`).

---

## 13. Publishing on YouTube

1. Keep the original Turkish video.
2. YouTube Studio → **Languages** → add English → upload `output_en.mp3` (or `.wav`) as the dub.
3. Viewers who prefer English audio can get that track automatically (player → Settings → Audio track), if your channel has multi-language audio enabled.

Uploading a **separate** English video is different: that is just another video, not an alternate track on the same page.

---

## 14. Problems & fixes

| What you see | What it usually means | What to do |
|--------------|----------------------|------------|
| `ffmpeg bulunamadı` | ffmpeg not installed | `sudo apt-get install -y ffmpeg` |
| Process killed / OOM | Not enough RAM | Add swap; close other apps; try `--max-duration-sec 40` first |
| `SKIPPED_NO_TRANSCRIPT` | No Turkish captions | Pick a video that has `tr` subtitles |
| YouTube blocked | Server IP limited | [Section 12](#12-if-youtube-blocks-your-server) |
| No `[rewrite_llm]` | Qwen not installed | Download model, or ignore (shorten/atempo still work) |
| `STILL_OVER` | Could not fit that line | Odd short segment or TTS too long; check that sentence |
| Coqui / license error | TOS flag missing | `export COQUI_TOS_AGREED=1` |
| First run very slow | Models downloading | Wait; next runs are faster |

### Reading fit logs

```text
[fit 0013] try0: 8.12s / win 3.66s | And then it moves forward…
[fit 0013] shorten: 'And then…' -> 'then…'
[fit 0013] try1: 4.03s / win 3.66s | then…
```

- `8.12s / win 3.66s` = spoken length vs allowed window  
- `shorten` / `rewrite` = text was changed, then spoken again  
- Only `try0` with a small overage and no shorten → usually a quiet **atempo** speed-up  

```text
[rewrite_llm] loading … (CPU)…
[rewrite_llm] ready
```

= Qwen is loading for the first rewrite (can take a minute and RAM).

---

## 15. Project files map

```text
main.py                 # program you run in the terminal
requirements.txt        # Python libraries list
.env.example            # sample secrets file (copy to .env)
src/
  config.py             # settings, paths, RAM-friendly defaults
  extractor.py          # captions + download audio
  segmenter.py          # merge cues + time windows
  voice_sampler.py      # build reference_voice.wav
  translator.py         # NLLB Turkish → English
  textfit.py            # shorten / rewrite helpers
  rewrite_llm.py        # optional Qwen rewriter
  synthesizer.py        # XTTS + fit-loop
  elevenlabs_synth.py   # ElevenLabs + same fit-loop
  openvoice_synth.py    # OpenVoice path
  assembler.py          # build final output_en.*
scripts/
  setup_vps.sh          # server bootstrap helper
  setup_openvoice.sh
  fetch_local_sync_vps.sh
tests/                  # automated checks
```

Run tests (optional):

```bash
source .venv/bin/activate
pip install pytest
python -m pytest tests/ -q
```

---

## 16. License & ethics

- This repo’s code: see `LICENSE` (add one when you publish if it is missing).
- Downloaded models keep **their own** licenses.
- Only process videos/voices you have rights to use. Voice cloning can be sensitive — get permission when needed.
- Default path uses no paid API. ElevenLabs is opt-in and billed by ElevenLabs.

---

## Acknowledgments

Built with open tools and models: [NLLB](https://huggingface.co/facebook/nllb-200-distilled-600M), [Coqui XTTS](https://github.com/coqui-ai/TTS), [Qwen2.5](https://huggingface.co/Qwen), `yt-dlp`, `youtube-transcript-api`, and `ffmpeg`.
