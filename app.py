import bisect
import os
import shutil
import tempfile
import threading
import time
import uuid

import httpx
import ollama
import sherpa_onnx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel, decode_audio
from pydantic import BaseModel

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")  # "cuda" or "cpu"
COMPUTE_TYPE = "float16" if WHISPER_DEVICE == "cuda" else "int8"
DIARIZATION_PROVIDER = os.getenv("DIARIZATION_PROVIDER", "cuda")  # "cuda" or "cpu"
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "gemma3:12b")
DIAR_DIR = "/models/diarization"
SAMPLE_RATE = 16000
JOB_TTL = 3600  # seconds an unread job is kept

SUMMARY_PROMPT = """You summarize meeting transcripts.
Write in Markdown using exactly these five headings, in this order, with bullets under each:

## Topics Discussed / Agenda
The main subjects covered, in the order they came up, each with a one-line gist.

## Decisions Made
What was agreed or decided, and by whom if stated.

## Open Questions
Questions raised but not resolved, and anything explicitly left for later.

## Action Items
One bullet per task: **owner** - task - due date. Write "owner not stated" or leave out the due date when the transcript doesn't give them.

## Other Learnings or Shares
Useful information, updates, or context people shared that isn't a decision or task.

If a section has nothing, write "None noted." under it rather than dropping the heading.
Work only from the transcript. It is machine-generated, so expect misheard words; don't invent details.
Speaker labels (Speaker 1, Speaker 2, ...) come from automatic voice separation and may be imperfect.
Output only the summary, with no preamble or closing remarks."""

app = FastAPI(title="Whisper Transcribe")
whisper = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=COMPUTE_TYPE)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
llm = ollama.Client(host=OLLAMA_HOST)

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()


def update_job(job_id: str, **fields) -> None:
    with jobs_lock:
        jobs[job_id].update(fields)


def make_diarizer(num_speakers: int) -> sherpa_onnx.OfflineSpeakerDiarization:
    threads = 2 if DIARIZATION_PROVIDER == "cuda" else (os.cpu_count() or 4)
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=f"{DIAR_DIR}/segmentation.onnx"
            ),
            num_threads=threads,
            provider=DIARIZATION_PROVIDER,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=f"{DIAR_DIR}/embedding.onnx", num_threads=threads, provider=DIARIZATION_PROVIDER
        ),
        # num_clusters=-1 means "detect the number of speakers"; threshold is used then.
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers if num_speakers > 0 else -1,
            threshold=float(os.getenv("DIARIZATION_THRESHOLD", "0.5")),
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("Invalid diarization config (model files missing?)")
    return sherpa_onnx.OfflineSpeakerDiarization(config)


# The process holds two onnxruntime builds: sherpa-onnx's bundled one and pip's (used by
# faster-whisper's VAD). sherpa's CUDA add-on crashes if pip's copy loads first, so load it
# now, before any job runs the VAD.
if DIARIZATION_PROVIDER == "cuda":
    make_diarizer(0)


def ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def speaker_at(t: float, turns, starts) -> int:
    """Speaker whose turn contains t, else the nearest turn's speaker (turns sorted by start)."""
    i = bisect.bisect_right(starts, t) - 1
    if i >= 0 and t <= turns[i].end:
        return turns[i].speaker
    candidates = [j for j in (i, i + 1) if 0 <= j < len(turns)]
    nearest = min(candidates, key=lambda j: min(abs(t - turns[j].start), abs(t - turns[j].end)))
    return turns[nearest].speaker


def label_speakers(words, turns) -> str:
    starts = [turn.start for turn in turns]
    # Number speakers in order of first appearance (Speaker 1 speaks first).
    order: dict[int, int] = {}
    blocks: list[list] = []  # [speaker_number, start_time, [words]]
    for w in words:
        raw = speaker_at((w.start + w.end) / 2, turns, starts)
        spk = order.setdefault(raw, len(order) + 1)
        if blocks and blocks[-1][0] == spk:
            blocks[-1][2].append(w.word)
        else:
            blocks.append([spk, w.start, [w.word]])
    return "\n\n".join(
        f"[{ts(start)}] Speaker {spk}: {''.join(ws).strip()}" for spk, start, ws in blocks
    )


def run_job(job_id: str, path: str, speakers: bool, num_speakers: int) -> None:
    try:
        update_job(job_id, stage="decoding")
        audio = decode_audio(path, sampling_rate=SAMPLE_RATE)

        update_job(job_id, stage="transcribing")
        seg_iter, info = whisper.transcribe(audio, vad_filter=True, word_timestamps=speakers)
        segments = []
        for seg in seg_iter:
            segments.append(seg)
            update_job(job_id, transcribe_pct=min(1.0, seg.end / max(info.duration, 1e-6)))
        update_job(job_id, transcribe_pct=1.0)

        text = "\n".join(s.text.strip() for s in segments)
        if speakers:
            update_job(job_id, stage="speakers")

            def on_progress(done: int, total: int) -> int:
                update_job(job_id, speakers_pct=done / max(total, 1))
                return 0  # 0 = keep going

            turns = make_diarizer(num_speakers).process(audio, callback=on_progress).sort_by_start_time()
            update_job(job_id, speakers_pct=1.0)
            words = [w for s in segments for w in (s.words or [])]
            if turns and words:
                text = label_speakers(words, turns)

        update_job(job_id, stage="done", result={
            "language": info.language, "duration": round(info.duration), "text": text,
        })
    except Exception as e:
        update_job(job_id, stage="error", error=f"Could not transcribe file: {e}")
    finally:
        os.remove(path)


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/transcribe")
def transcribe(
    file: UploadFile = File(...),
    speakers: bool = Form(False),
    num_speakers: int = Form(0),  # 0 = auto-detect
):
    suffix = os.path.splitext(file.filename or "")[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        path = tmp.name

    job_id = uuid.uuid4().hex
    now = time.time()
    with jobs_lock:
        for old in [k for k, j in jobs.items() if now - j["started"] > JOB_TTL]:
            del jobs[old]
        jobs[job_id] = {"stage": "queued", "transcribe_pct": 0.0, "speakers_pct": 0.0,
                        "speakers": speakers, "started": now, "result": None, "error": None}
    threading.Thread(target=run_job, args=(job_id, path, speakers, num_speakers), daemon=True).start()
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job (it may have expired or the server restarted).")
        state = dict(job)
        if job["stage"] in ("done", "error"):
            del jobs[job_id]  # finished jobs are returned once, then dropped
    return state


def local_models() -> list[str]:
    """Ollama models stored and run on this machine.

    Ollama cloud models (names ending in "cloud", remote_host set) run on ollama.com, so they
    are excluded: transcripts never leave this machine. Read from the HTTP API because the
    ollama library drops the remote_host field.
    """
    try:
        r = httpx.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
        r.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(502, "Could not reach Ollama. Is the Ollama app running?")
    return [m["model"] for m in r.json().get("models", [])
            if not m.get("remote_host") and not m["model"].endswith("cloud")]


@app.get("/models")
def models():
    """Local Ollama models that can generate text (embedding-only models can't summarize)."""
    names = []
    for name in local_models():
        try:
            caps = getattr(llm.show(name), "capabilities", None) or []
        except ollama.ResponseError:
            caps = []
        if not caps or "completion" in caps:
            names.append(name)
    names.sort()
    return {"models": names, "default": SUMMARY_MODEL if SUMMARY_MODEL in names else (names[0] if names else None)}


class SummaryRequest(BaseModel):
    transcript: str
    model: str | None = None  # Ollama model name; SUMMARY_MODEL if omitted


@app.post("/summarize")
def summarize(req: SummaryRequest):
    transcript = req.transcript.strip()
    if not transcript:
        raise HTTPException(400, "Transcript is empty.")
    # Ollama silently drops the start of over-long input, so refuse instead.
    # 32k tokens fits fully on a 16 GB GPU next to Whisper (~2.5 h of speech).
    if len(transcript) // 4 + 2000 > 32768:  # ~4 chars/token, plus room for the summary
        raise HTTPException(413, "Transcript is too long to summarize in one pass (over ~2.5 hours).")
    model = req.model or SUMMARY_MODEL
    if model not in local_models():
        raise HTTPException(400, f"'{model}' is not a local Ollama model. Only models on this machine can be used.")
    try:
        resp = llm.chat(
            model=model,
            messages=[
                {"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": f"<transcript>\n{transcript}\n</transcript>"},
            ],
            options={"num_ctx": 32768},
        )
    except ollama.ResponseError as e:
        raise HTTPException(502, f"Ollama error: {e.error}")
    except ConnectionError:
        raise HTTPException(502, "Could not reach Ollama. Is the Ollama app running?")
    return {"summary": resp.message.content}
