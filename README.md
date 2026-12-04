# Teacher Lens

Upload a classroom lesson video and get back one timeline: **what the teacher said** (each sentence timed, in Hindi,
Marathi or English) and **what was on the board** at that moment (each board read by a fine-tuned vision-language
model). There is also a stand-alone **board reader** that skips the model when the board has not changed.

Teacher Lens has no speech or OCR models of its own. It calls our hosted speech (ASR) and OCR services:

| Part | Runs in | Endpoint |
|---|---|---|
| Speech to text | **ASR service** (CPU) | `POST {ASR_URL}/v1/auto/transcribe`: Hindi / Marathi / English chosen per sentence |
| Board OCR (a hint for the VLM) | **OCR service** (CPU) | `POST {OCR_URL}/v1/read?mode=board` |
| Board tracker (teacher masked out, writes, erases) | **Teacher Lens** (GPU) | inside the lesson job |
| Board reader: Qwen3.5-2B + our LoRA `ft_v3` | **Teacher Lens** (GPU) | `POST /v1/board/read`; the lesson job uses the same function |

All examples below are **real responses** from the running service. The test inputs are a synthetic lesson video
and synthetic boards, plus public test-set speech clips (FLEURS, Svarah, CC-BY-4.0). No classroom recordings are used.

---

## Contents

1. [How a lesson is processed](#1-how-a-lesson-is-processed)
2. [Authentication, limits, errors](#2-authentication-limits-errors)
3. [Endpoints](#3-endpoints)
   - [GET /v1/health](#get-v1health)
   - [GET /v1/models](#get-v1models)
   - [GET /v1/services](#get-v1services)
   - [POST /v1/board/read](#post-v1boardread)
   - [POST /v1/lesson](#post-v1lesson)
   - [GET /v1/jobs/{job_id}](#get-v1jobsjob_id)
4. [The ASR and OCR endpoints Teacher Lens calls](#4-the-asr-and-ocr-endpoints-teacher-lens-calls)
5. [Try it](#5-try-it)
6. [Run it (server / Docker)](#6-run-it)
7. [Privacy](#7-privacy)
8. [Code map](#8-code-map)

---

## 1. How a lesson is processed

```
 Your backend
     │ POST /v1/lesson (video)  ──►  202 {"job_id"}       then poll GET /v1/jobs/{job_id}
     ▼
┌──────────────────────────── Teacher Lens (GPU) ────────────────────────────┐
│ 1. ffmpeg: audio out of the video (FLAC)                                   │
│ 2. at the same time:                                                       │
│    a) audio ──HTTP──► ASR service /v1/auto/transcribe ──► timed sentences  │
│    b) board tracker: 2 frames/s, teacher masked out, chalk found,          │
│       every write / erase, a "board state" saved before each erase + end   │
│ 3. each board state on screen >= 10 s:                                     │
│      same chalk as the last state read? ──► reuse that reading (no OCR, no VLM)│
│      changed? ──► OCR service ?mode=board ──► text hint                    │
│                   ──► VLM reads the board picture + hint                   │
│ 4. timeline: EVERY sentence + the board on screen then                     │
│ 5. video / audio / pictures deleted; result kept in memory for 1 hour      │
└────────────────────────────────────────────────────────────────────────────┘
```

**Speech is always transcribed in full.** The "board unchanged" check only skips board reading (OCR and VLM). It
never skips speech. Every sentence is in the timeline, with `"board": "changed"` (plus the new board text),
`"same as before"` or `"no writing yet"`.

**Speech (ASR service, `lang=auto`)**
1. A voice detector (Silero VAD) finds speech. A pause of 0.5 s ends a sentence, and a sentence is at most 15 s.
2. The language of each sentence is chosen by a small classifier fitted on labelled public clips. It combines how
   confident each model is with how Marathi-like the words are, and gets 93.7% right on public test clips.
3. That language's model then writes the sentence.

**Board tracker (`lens/board2.py`)**
1. A person-segmentation model marks the teacher, and those pixels are ignored. A teacher standing in front of the
   board is never taken for writing.
2. Chalk is measured against the local board shade, so a room getting lighter or darker does not count.
3. Writing must be seen for 1 s to count. Removal must be seen for 1.5 s.

**Board unchanged (`lens/board_same.py`)**
- Small camera shifts (3 px), the picture border and specks under 12 px are ignored.
- **Unchanged** means fewer than 40 px of new chalk and fewer than 40 px of removed chalk.

**Board reading**
- Our OCR's board reader reads the board first. The VLM then reads the picture with that text as a hint.
- If the VLM gets stuck repeating a line, it reads once more with a penalty against repeats. If it still repeats,
  the repeats are cut and the board is flagged (`"loop"`).

**Time (RTX 3080)**

| Video | Speech + tracker (in parallel) | OCR | VLM | Total |
|---|---|---|---|---|
| 25.6-min real lesson, 27 boards read | 10.4 min | 55 s | 2.4 min | 13.9 min (0.54 × video length) |
| 3-min synthetic lesson, 3 boards read | 50 s | 6 s | 8 s | 65 s |

One lesson is processed at a time, and further lessons wait in a queue.

**GPU memory**
- The VLM uses about 4.6 GB, and the board tracker peaks at about 2.7 GB.
- If less than `TRACKER_GPU_MB` (default 2800) is free, the VLM moves to CPU memory while the tracker runs and moves
  back afterwards. `/v1/board/read` calls wait during that time.

---

## 2. Authentication, limits, errors

Every call except `GET /v1/health` and `/docs` needs a key: `Authorization: Bearer sk_lens_...`, or
`X-API-Key: sk_lens_...`. Keys are made on the server with `python -m lens.keys add "Team name"`. The key is printed
once, and only a SHA-256 hash is stored.

> Call the API from your backend. Never put a key in browser or mobile-app code.

**Default limits per key** (shown by `GET /v1/models`):

| Limit | Default |
|---|---|
| Requests per minute | 30 |
| Minutes of lesson video per day | 300 |
| Lesson video size | 4096 MB |
| Board picture size | 20 MB |
| Lessons waiting or running, per key / in total | 2 / 4 |
| Results kept | 1 hour after the job ends |

**Errors.** The body is always `{"detail": "..."}`, except for failed jobs (see `GET /v1/jobs`).

| Code | When | Example body |
|---|---|---|
| 400 | Not a readable image, empty file, or a file with no video stream | `{"detail": "not a readable image"}` |
| 401 | Missing, wrong or revoked key | `{"detail": "missing or invalid API key"}` |
| 403 | Connection not from an allowed address (the proxy) | `{"detail": "forbidden"}` |
| 404 | No such job, or another key's job | `{"detail": "no such job (results are kept for 1 hour)"}` |
| 411 | Upload without `Content-Length` | `{"detail": "Content-Length required"}` |
| 413 | File over the size limit | `{"detail": "file larger than 4096 MB"}` |
| 429 | Over a limit | `{"detail": "limit of 30 requests per minute reached"}` |
| 503 | Too many lessons queued | `{"detail": "busy, please try again later"}` |

---

## 3. Endpoints

Base URL: `http://127.0.0.1:7868` on the server, or `https://<your-proxy>/lens` behind the HTTPS proxy.
Interactive docs: `{BASE}/docs`.

| Method and path | Key | Purpose |
|---|---|---|
| `GET /v1/health` | no | Is the service up, is the VLM loaded |
| `GET /v1/models` | yes | Models, measured scores, this key's limits |
| `GET /v1/services` | yes | The ASR / OCR services in use, and whether they answer now |
| `POST /v1/board/read` | yes | One board picture → its text (skips the VLM if unchanged) |
| `POST /v1/lesson` | yes | A lesson video → a job id |
| `GET /v1/jobs/{job_id}` | yes | Status, step, progress and result of a lesson job |

### GET /v1/health

```bash
curl http://127.0.0.1:7868/v1/health
```
```json
{"ok": true, "vlm_loaded": true, "lessons_running": 0}
```

### GET /v1/models

```bash
curl -H "Authorization: Bearer $LENS_KEY" http://127.0.0.1:7868/v1/models
```
```json
{
  "board_reader": "Qwen3.5-2B (Alibaba, Apache-2.0) + our LoRA ft_v3, given our OCR's reading as a hint",
  "speech": "our ASR: IndicConformer hi/mr (AI4Bharat, MIT), Parakeet en (NVIDIA, CC-BY-4.0), language per sentence",
  "tested_board_chrf": {"board_test": 88.5, "board_math": 92.2, "board_content": 83.3},
  "note": "chrF++ 0-100 on our synthetic board test sets (no labelled real classroom boards exist yet)",
  "limits": {"requests_per_minute": 30, "minutes_of_video_per_day": 300, "video_max_mb": 4096, "image_max_mb": 20}
}
```

### GET /v1/services

```bash
curl -H "Authorization: Bearer $LENS_KEY" http://127.0.0.1:7868/v1/services
```
```json
{
  "asr": {"url": "http://127.0.0.1:7865", "up": true, "used_for": "speech, lang=auto"},
  "ocr": {"url": "http://127.0.0.1:7866", "up": true, "used_for": "board hints, mode=board"},
  "vlm": {"model": "Qwen/Qwen3.5-2B", "adapter": "final", "loaded": true,
          "used_for": "board reading, in this service (POST /v1/board/read)"}
}
```

### POST /v1/board/read

Reads one board picture. Use it for photos or a camera watching a board.

**Request:** `multipart/form-data`

| Field | Required | Meaning |
|---|---|---|
| `file` | yes | JPG / PNG / WebP picture of the board, up to 20 MB |
| `session` | no | Any id for one board being watched (e.g. `class-7b-maths`). The picture is compared with the last one **read** in this session. If the board is unchanged, the VLM is not run and that reading is returned. Sessions expire 1 hour after their last use |
| `hint` | no | Your own OCR text of the same board, given to the VLM |
| `force` | no | `true`: read even if unchanged |

The three calls below are real and use one `session`:

1. **First picture: read by the VLM.**

   ```bash
   curl -H "Authorization: Bearer $LENS_KEY" -F "file=@board.jpg" -F "session=class-7b-maths" \
        http://127.0.0.1:7868/v1/board/read
   ```
   ```json
   {"status": "read", "vlm_run": true,
    "text": "F = m x a\n1. A portion of the\nm=\\frac{3\\pm \\sqrt{277}}{2\\times 3}",
    "compute_s": 2.57}
   ```

2. **Same board again: no VLM, answered in 0.07 s.**

   ```json
   {"status": "unchanged", "vlm_run": false,
    "text": "F = m x a\n1. A portion of the\nm=\\frac{3\\pm \\sqrt{277}}{2\\times 3}",
    "change": {"new": 0, "gone": 0, "frac": 0.0},
    "note": "the board shows nothing new since the last reading in this session; that reading is returned",
    "compute_s": 0.07}
   ```

3. **A new line was written: read again.**

   ```json
   {"status": "read", "vlm_run": true,
    "text": "F = m x a\n1. A portion of the\nm=\\frac{3\\pm \\sqrt{277}}{2\\times 3}\nv = u + at",
    "compute_s": 2.92,
    "change": {"new": 1267, "gone": 0, "frac": 0.3179}}
   ```

| Field | Meaning |
|---|---|
| `status` | `read` (the VLM read it) or `unchanged` (the earlier reading is returned) |
| `vlm_run` | Whether the VLM ran for this call |
| `text` | The board text, line by line. Maths is written as LaTeX (`\frac{..}{..}`) |
| `change` | Compared with the last picture read in this session: `new` / `gone` = pixels of chalk added / removed; `frac` = share of the chalk that changed. Absent on a session's first picture, or if the picture size changed (then it is always read) |
| `loop` | Only if the model repeated itself: `fixed by re-reading` or `repeated lines cut` |
| `compute_s` | Time taken, in seconds |

### POST /v1/lesson

Starts processing a lesson video.

**Request:** `multipart/form-data`, field `file`: any video ffmpeg reads (mp4, mkv, mov, webm …), up to 4096 MB.
A video without a sound track works too: the board is read and the timeline is empty.

```bash
curl -H "Authorization: Bearer $LENS_KEY" -F "file=@lesson.mp4" http://127.0.0.1:7868/v1/lesson
```

**Response `202`:**
```json
{"job_id": "67beb8cc00e27dee", "status": "queued", "poll": "/v1/jobs/67beb8cc00e27dee"}
```

### GET /v1/jobs/{job_id}

Poll every 5–10 s until `status` is `done` or `failed`. Only the key that made the job can read it.

```bash
curl -H "Authorization: Bearer $LENS_KEY" http://127.0.0.1:7868/v1/jobs/67beb8cc00e27dee
```

**While running (`200`):**
```json
{"job_id": "67beb8cc00e27dee", "status": "running", "step": "speech (ASR API) + board tracking", "progress": 0.25}
```

| `step` | `progress` |
|---|---|
| `waiting` (queued behind another lesson) | 0 |
| `audio` | 0 |
| `speech (ASR API) + board tracking` | 0.25 |
| `board reading (OCR API hint + VLM)` | 0.5 → 0.75, rising with each board |
| `timeline` | 0.75 |
| `done` | 1.0 |

**Done (`200`).** This is the real result for a 3-minute synthetic lesson with public speech clips.

```json
{
  "job_id": "67beb8cc00e27dee", "status": "done", "step": "done", "progress": 1.0,
  "video": {"duration_s": 176.7, "width": 1280, "height": 720},
  "summary": {
    "sentences": 5, "board_states": 3, "board_states_used": 3,
    "vlm_runs": 3, "vlm_skipped_board_unchanged": 0,
    "board_writes": 9, "board_erases": 2,
    "has_audio": true, "asr_languages": {"hi": 2, "mr": 2, "en": 1},
    "vlm_moved_off_gpu_during_tracking": true
  },
  "timeline": [
    {"start": 13.23, "end": 16.21, "lang": "mr", "speech": "ऐसी कोई वैश्विक परिभाषा नाही है",
     "board_state": "state_00", "board": "changed",
     "board_text": "जाती है।\n3. 10\n8. Kurosawa saw\nनेताजी विद्यामन्दिर"},
    {"start": 16.49, "end": 26.42, "lang": "hi",
     "speech": "जिसके लिए निर्मित सामान एंटीक होते हैं कुछ कर एजेंसियां सौ साल से पुराने सामान को एंटीक के तौर पर परिभाषित करती है",
     "board_state": "state_00", "board": "same as before"},
    {"start": 55.63, "end": 66.93, "lang": "mr",
     "speech": "जे कोणी उंच भागात किंवा पर्वतांवरील रस्त्यावरून गाडी चालवणार आहेत त्यांनी हिम बर्फ किंवा गोठणबिंदू खालील तापमानाची शक्यता विचारात घ्यावी",
     "board_state": "state_00", "board": "same as before"},
    {"start": 100.14, "end": 102.71, "lang": "en", "speech": "Nepal virus belongs to the",
     "board_state": "state_01", "board": "changed",
     "board_text": "जाती है।\n3. 19\nठपलों।से बनी इस होर्ल\nठेसही निधापत्रि\nbugidas\nमें"},
    {"start": 140.43, "end": 149.91, "lang": "hi",
     "speech": "अपनी सरकार के अलावा आप अन्य देशों की सरकारों की सलाह ले सकते हैं हालांकि उनकी सलाह उनके नागरिकों को ध्यान में रखकर दी जाती है",
     "board_state": "state_02", "board": "changed",
     "board_text": "टीक होने में\nपॉटर और पारस पस्थर\nट्यलों से बनी इस होर्ल"}
  ],
  "board_states": [
    {"id": "state_00", "t_from": 5.5, "t_to": 79.5, "read": "vlm", "vlm_s": 2.62,
     "text": "जाती है।\n3. 10\n8. Kurosawa saw\nनेताजी विद्यामन्दिर",
     "ocr_hint": "8. Kurosawa saw\nजाती है।\n3. x\nनेताजी विद्यामन्दिर"},
    {"id": "state_01", "t_from": 82.5, "t_to": 117.0, "read": "vlm", "vlm_s": 3.2,
     "text": "जाती है।\n3. 19\nठपलों।से बनी इस होर्ल\nठेसही निधापत्रि\nbugidas\nमें",
     "ocr_hint": "जाती है।\n3. |    ठपलों।से बनी इस होर्ल\nठेसही निधयापत्रिbugidas",
     "change": {"new": 5619, "gone": 1949, "frac": 0.7842}},
    {"id": "state_02", "t_from": 120.0, "t_to": 176.5, "read": "vlm", "vlm_s": 2.45,
     "text": "टीक होने में\nपॉटर और पारस पस्थर\nट्यलों से बनी इस होर्ल",
     "ocr_hint": "टीक होने में\nठपलों।से बनी इस होर्ल\nपॉटर और पारंस पस्थर",
     "change": {"new": 2667, "gone": 5224, "frac": 0.8177}}
  ],
  "board_events": [
    {"type": "write", "t_start": 6.0, "t_end": 7.5, "where": "top-left", "order": 1},
    {"type": "write", "t_start": 9.0, "t_end": 9.5, "where": "top-left", "order": 2},
    {"type": "write", "t_start": 13.0, "t_end": 18.0, "where": "middle-left", "order": 3},
    {"type": "write", "t_start": 72.5, "t_end": 80.0, "where": "top-right", "order": 4},
    {"type": "erase", "t_start": 82.0, "t_end": 85.0, "where": "top-right", "order": 5},
    {"type": "write", "t_start": 84.5, "t_end": 95.5, "where": "top-right", "order": 6},
    {"type": "write", "t_start": 108.5, "t_end": 115.0, "where": "middle-left", "order": 7},
    {"type": "write", "t_start": 116.5, "t_end": 118.0, "where": "bottom-left", "order": 8},
    {"type": "erase", "t_start": 119.5, "t_end": 127.5, "where": "middle-left", "order": 9},
    {"type": "write", "t_start": 123.0, "t_end": 125.5, "where": "top-left", "order": 10},
    {"type": "write", "t_start": 129.0, "t_end": 133.0, "where": "middle-left", "order": 11}
  ],
  "latency_s": {"audio": 0.4, "speech + board tracking": 50.0, "board OCR": 6.1,
                "board reading (VLM)": 8.4, "timeline": 0.0, "total": 65.0},
  "real_time_factor": 0.368
}
```

The synthetic boards use deliberately messy handwriting, so the board text above has reading errors. Real chalk
boards score higher; see `GET /v1/models`. In the first sentence, a short opening piece of a Hindi sentence was
labelled Marathi: very short fragments are the hardest case for the language choice.

**Result fields**

| Field | Meaning |
|---|---|
| `video` | Length (s) and size of the video |
| `summary.sentences` | Sentences spoken (all of them are in `timeline`) |
| `summary.board_states` / `board_states_used` | Board states found / those on screen at least 10 s (the ones read) |
| `summary.vlm_runs` / `vlm_skipped_board_unchanged` | Boards read by the VLM / boards skipped because nothing had changed |
| `summary.board_writes` / `board_erases` | Number of write and erase events |
| `summary.has_audio` | `false` if the video has no sound track (then `timeline` is empty) |
| `summary.asr_languages` | Sentences per language |
| `summary.vlm_moved_off_gpu_during_tracking` | The VLM waited in CPU memory to make room for the tracker |
| `timeline[]` | **Every** sentence: `start`, `end` (s), `lang` (`hi`/`mr`/`en`), `speech`, `board_state` (id, or `null` before any writing), `board` (`changed` / `same as before` / `no writing yet`), and `board_text` when `changed`. For other sentences, look the board up in `board_states` by `board_state` |
| `board_states[]` | `id`, `t_from`, `t_to` (s), `text` (VLM reading), `read` (`vlm`, or `same as state_XX (OCR and VLM not run)`), `ocr_hint`, `vlm_s`, `change` (against the last state read), `loop` (if any) |
| `board_events[]` | `type` (`write` / `erase`), `t_start`, `t_end` (s), `where` (`top-left` … `bottom-right`), `order` |
| `latency_s` | Seconds per step, and `total` |
| `real_time_factor` | Processing time ÷ video length |

**Failed.** The code is `400` if the file is the problem, `500` otherwise:
```json
{"job_id": "fcd16c2866f2d212", "status": "failed", "step": "audio", "progress": 0.0,
 "error": "ValueError: no video stream in the file"}
```

---

## 4. The ASR and OCR endpoints Teacher Lens calls

These are our separate speech and OCR services, with their own keys. Teacher Lens uses them, and you can call them
directly too.

### Speech: `POST {ASR_URL}/v1/auto/transcribe`

Any audio or video file (up to 100 MB / 90 min). The language is chosen per sentence. The key must be allowed
`en,hi,mr`. Add `?wait=false` to get a job id at once, then poll `GET {ASR_URL}/v1/jobs/{id}`.

```bash
curl -H "Authorization: Bearer $ASR_KEY" -F "file=@audio.wav" "$ASR_URL/v1/auto/transcribe"
```
```json
{
  "job_id": "be5c6d94ca7bc63c", "lang": "auto", "status": "done", "progress": 1.0,
  "text": "जे कोणी उंच भागात किंवा पर्वतांवरील रस्त्यावरून गाडी चालवणार आहेत त्यांनी हिम बर्फ किंवा गोठणबिंदूखालील तापमानाची शक्यता विचारात घ्यावी Nepa virus belongs to the",
  "sentences": [
    {"start": 1.61, "end": 13.24, "lang": "mr",
     "p": {"en": 0.0417, "hi": 0.0032, "mr": 0.9551}, "conf": {"hi": 0.8712, "mr": 0.9834, "en": 0.6454},
     "text": "जे कोणी उंच भागात किंवा पर्वतांवरील रस्त्यावरून गाडी चालवणार आहेत त्यांनी हिम बर्फ किंवा गोठणबिंदूखालील तापमानाची शक्यता विचारात घ्यावी"},
    {"start": 46.15, "end": 48.73, "lang": "en",
     "p": {"en": 0.9862, "hi": 0.0052, "mr": 0.0086}, "conf": {"hi": 0.6423, "mr": 0.2792, "en": 0.8593},
     "text": "Nepa virus belongs to the"}
  ],
  "languages": {"hi": 0, "mr": 1, "en": 1},
  "audio_s": 50.0, "compute_s": 5.08
}
```

| Field | Meaning |
|---|---|
| `sentences[].lang` | The language chosen for that sentence |
| `sentences[].p` | Probability of each language |
| `sentences[].conf` | Each model's confidence on the sentence |
| `languages` | Sentences per language |

The ASR service also has `POST /v1/{hi|mr|en}/transcribe` for one known language, and live streaming over a
WebSocket at `/v1/{hi|mr|en}/stream`. Live streaming works with one language only.

### Board OCR: `POST {OCR_URL}/v1/read?mode=board`

A board picture → its text, with blank lines removed. It uses the board-trained line reader `rec_v37o`.

```bash
curl -H "Authorization: Bearer $OCR_KEY" -F "file=@board.jpg" "$OCR_URL/v1/read?mode=board"
```
```json
{"job_id": "d92cb4bdff47aadf", "status": "done", "progress": 1.0, "file": "board.jpg", "kind": "image",
 "total_pages": 1, "pages_read": 1,
 "pages": [{"page": 1, "width": 1280, "height": 750, "rotated": 0, "text": "1. A portion of the"}],
 "compute_s": 0.25}
```

OCR alone misses handwriting and maths that the VLM reads; compare this with the `/v1/board/read` answer for the
same board above. That is why the VLM is used, with this OCR text as a hint.

---

## 5. Try it

`client/lens_try.py` needs only Python 3, no packages:

```bash
export LENS_KEY=sk_lens_...   LENS_URL=http://127.0.0.1:7868
python client/lens_try.py health
python client/lens_try.py board board1.jpg board2.jpg        # the 2nd: "unchanged" if nothing new was written
python client/lens_try.py lesson lesson.mp4 --out result.json
```

---

## 6. Run it

**On a server (no Docker).** Use a Python 3.12 environment with `docker/requirements.txt`, an NVIDIA GPU and
ffmpeg. Put the LoRA adapter in `runs/ft_v3/final`. It is not in git; ask the maintainers.

```bash
export ASR_URL=http://127.0.0.1:7865  OCR_URL=http://127.0.0.1:7866
# keys for those services: ASR_KEY / OCR_KEY, or the files api/asr_key and api/ocr_key (chmod 600)
python -m lens.keys add "My team"                  # a Teacher Lens key, printed once
python -m lens.api --port 7868 --host 127.0.0.1 [--allow PROXY_IP_OR_RANGE]
```

**Docker** (NVIDIA GPU and NVIDIA Container Toolkit on the host):

```bash
./deploy/prepare.sh                  # copies the adapter (runs/ft_v3/final, 108 MB) into models/ft_v3
docker build -t teacher-lens:1.0 .
cd deploy && docker compose up -d    # .env next to docker-compose.yml: ASR_URL, OCR_URL, ASR_KEY, OCR_KEY
docker compose exec lens python -m lens.keys add "My team"
```

The image holds:
- the code and the exact package versions it was measured with (torch 2.14.1 + CUDA 13 wheels, unsloth 2026.10);
- Qwen3.5-2B and the person model, both fetched at build time;
- our adapter.

The container downloads nothing at run time and does not run as root. Keys and the usage log are kept in the volume
mounted at `/app/api`.

| Setting | Default | Meaning |
|---|---|---|
| `ASR_URL`, `OCR_URL` | `http://127.0.0.1:7865`, `http://127.0.0.1:7866` (Docker: `http://asr:7865`, `http://ocr:7866`) | Our speech and OCR services |
| `ASR_KEY`, `OCR_KEY` | files `api/asr_key`, `api/ocr_key` | Their keys (ASR key allowed `en,hi,mr`) |
| `VLM_BASE`, `VLM_ADAPTER` | `Qwen/Qwen3.5-2B`, `runs/ft_v3/final` | The board reader |
| `TRACKER_GPU_MB` | 2800 | If less GPU memory is free, the VLM waits in CPU memory while the tracker runs |
| `ALLOW_FROM` | empty | Who may connect besides the machine itself (the reverse proxy): IPs or ranges, comma separated |
| `PROXY_PREFIX` | `/lens` | The public path behind the proxy (so `/docs` works there) |
| `LENS_WORK` | system temp folder | Private work folder for lesson jobs |
| `LENS_THREADS` | 8 | CPU threads for the steps run here |

**Needs:**

| | Size |
|---|---|
| GPU | about 7.5 GB free, or less with the CPU fallback above |
| RAM | about 8 GB |
| Disk | about 12 GB for the image |

The ASR and OCR services must also be reachable.

---

## 7. Privacy

Lesson videos show minors.
- A lesson's video, audio, frames and board pictures are written only to a private (0700) folder for that job.
  The folder is deleted when the job ends, whether it succeeded or failed.
- Results are kept in memory only, for 1 hour.
- The usage log (`api/usage.jsonl`) has key, endpoint, minutes and compute time. It never has video, audio,
  pictures or text.
- No lesson data is in this repository, and `.gitignore` / `.dockerignore` keep data and runs out.

---

## 8. Code map

| Path | What |
|---|---|
| `lens/api.py` | The API |
| `lens/board2.py`, `lens/person.py`, `lens/board.py` | Board tracker, person mask, board area |
| `lens/board_same.py`, `lens/board_same_test.py` | "Board unchanged" check and its self-test |
| `lens/vlm_read.py`, `vlm/bench.py` | VLM reading (prompt, picture preparation, loop guard), model loading |
| `lens/transcribe.py`, `lens/lid.py` | The speech steps as stand-alone tools (the ASR service's `auto` uses the same code) |
| `lens/ocr_states.py` | OCR of board states as a stand-alone tool (the OCR service's `board` mode does the same) |
| `lens/keys.py` | API keys |
| `vlm/` | Synthetic board data, fine-tuning and benchmarks |
| `scripts/` | Measurement and training chains |
| `client/lens_try.py` | Try the API |
| `Dockerfile`, `docker/`, `deploy/` | Container |
