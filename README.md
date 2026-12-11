# Meeting Transcription

A small web app that runs on your own computer. Upload a recording of a meeting and it:

1. Transcribes it with Whisper (faster-whisper, on your NVIDIA GPU).
2. Optionally labels who is speaking (Speaker 1, Speaker 2, ...) with sherpa-onnx.
3. Summarizes it with a language model you run locally in Ollama.

Nothing is sent to an outside service. The summary step only accepts models stored on your machine
(see [Privacy](#privacy-local-models-only)).

## Requirements

- An NVIDIA GPU. It was built and tested on a 16 GB card; smaller cards work with a smaller Whisper model
  (see `WHISPER_MODEL` below).
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) with GPU support (on Windows: the WSL 2
  backend and a current NVIDIA driver).
- [Ollama](https://ollama.com/) running on the same computer, with at least one text model pulled, for example:

  ```powershell
  ollama pull gemma3:12b
  ```

## Quick start

From this folder:

```powershell
docker compose up -d --build
```

Then open <http://localhost:8000>. The first start downloads the Whisper model (about 1.6 GB); later starts reuse it.

To use the app: choose an audio or video file, tick **Separate speakers** if you want speaker labels
(setting the number of speakers, when you know it, improves accuracy), and click **Transcribe**.
When the transcript appears, pick a model in the **Model** dropdown and click **Summarize**.
Both boxes can be edited, copied or downloaded.

To stop the app: `docker compose down`.

## Changing settings

Most settings are environment variables in `docker-compose.yml`, under `environment:`. Uncomment or edit a line,
then apply it with:

```powershell
docker compose up -d
```

No rebuild is needed for these.

| Setting | Default | What it does |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://host.docker.internal:11434` | Where Ollama is running. The default points at Ollama on the same computer. |
| `SUMMARY_MODEL` | `gemma3:12b` | The model selected in the dropdown the first time the page is opened. After that, the page remembers the last choice. |
| `WHISPER_MODEL` | `large-v3-turbo` | Transcription model: `tiny`, `base`, `small`, `medium`, `large-v3` or `large-v3-turbo`. Smaller is faster and needs less GPU memory, but makes more mistakes. `large-v3-turbo` is nearly as accurate as `large-v3` and much faster. A new model is downloaded on the next start. |
| `WHISPER_DEVICE` | `cuda` | `cuda` runs Whisper on the GPU. `cpu` works without an NVIDIA GPU (also delete the `deploy:` block), but is many times slower. |
| `DIARIZATION_PROVIDER` | `cpu` | Where speaker separation runs. Leave it on `cpu`: measured on a 10-minute file it took 36 s on the CPU and 78 s on the GPU. |
| `DIARIZATION_THRESHOLD` | `0.5` | Only used when the number of speakers is left at 0 (auto). Raise it (e.g. `0.6`) if one person is being split into several speakers; lower it (e.g. `0.4`) if different people are being merged into one. |

To use a different port, change the left-hand number in `ports:` (for example `"8080:8000"`), then open
`http://localhost:8080`.

## Changing the summary prompt

The instructions given to the summary model are the `SUMMARY_PROMPT` text near the top of `app.py`.
By default it asks for five sections: Topics Discussed / Agenda, Decisions Made, Open Questions,
Action Items, and Other Learnings or Shares.

1. Edit the text between the triple quotes (`"""`) in `app.py`.
2. Rebuild, because the code is copied into the Docker image:

   ```powershell
   docker compose up -d --build
   ```

3. Click **Summarize** again on an existing transcript to see the result.

Tips:

- The headings you write in the prompt are the headings you get, so this is where to add, remove or rename sections.
- Keep the lines telling the model to work only from the transcript and that speaker labels may be imperfect.
  They reduce invented details.
- Small models follow long, detailed prompts less reliably. If a model ignores the format, try a larger one.

## Other settings in app.py

These are fixed in the code. Change them in `app.py`, then rebuild with `docker compose up -d --build`.

| Setting | Where | What it does |
| --- | --- | --- |
| `num_ctx` (32768) and the length check before it | `summarize()` | How much text the summary model reads at once: about 2.5 hours of speech. Longer transcripts are refused rather than silently cut. Raising it needs more GPU memory, and the model itself must support the larger size. |
| `JOB_TTL` | top of file | How long (seconds) a finished transcription waits to be collected before it is discarded. |
| `min_duration_on`, `min_duration_off` | `make_diarizer()` | Shortest speech turn and shortest pause the speaker separation keeps, in seconds. |
| `vad_filter=True` | `run_job()` | Skips silence before transcribing. This speeds things up and stops Whisper inventing text during long silences. |

## Privacy: local models only

The **Model** dropdown lists only models that are stored on this computer and can generate text. Ollama cloud
models (names ending in `cloud`) run on Ollama's servers, so they are left out, and the app refuses them even if
one is requested directly. This is done by `local_models()` in `app.py`.

Some local models are poor at summaries: coding models (for example `codellama`, `qwen2.5-coder`) and
image models (for example `llava`). General chat models such as `gemma3`, `qwen2.5`, `phi4` or `gpt-oss`
work better. For long meetings, use a model that supports at least 32k tokens of context.

## Troubleshooting

- **The progress bar stops for a while when speaker separation starts.** This is expected. The first stage of
  speaker separation can't report progress. It takes about 12 s per 10 minutes of audio (about 2.5 minutes for a
  2-hour recording), then the bar moves again.
- **The dropdown says "Ollama unavailable".** Start the Ollama app, then switch away from the browser tab and back,
  or reload the page.
- **"port is already allocated" when starting.** Something else is using port 8000. Change the port as described
  above.
- **The container can't see the GPU.** Check Docker's GPU support with:

  ```powershell
  docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
  ```

  If that fails, update the NVIDIA driver and Docker Desktop.
- **To see what the app is doing:** `docker compose logs -f`.

## License

The code in this folder is released under the MIT License; see [LICENSE.md](LICENSE.md).

The app depends on third-party software and models, which keep their own licenses:

| Component | License |
| --- | --- |
| fastapi, faster-whisper, ollama, onnxruntime, ctranslate2, pydantic | MIT |
| uvicorn, httpx, PyAV, numpy | BSD-3-Clause (numpy also includes other permissive licenses) |
| sherpa-onnx, python-multipart, huggingface-hub, tokenizers | Apache-2.0 |
| FFmpeg, bundled inside the PyAV package (includes x264 and x265) | GPL-3.0-or-later |
| Whisper large-v3-turbo model; pyannote segmentation-3.0 model | MIT |
| NVIDIA NeMo TitaNet-small speaker model | CC-BY-4.0 |
| `nvidia/cuda` base image | NVIDIA Deep Learning Container License |

Notes:

- None of these are included in this folder. Docker downloads them when you build the image.
- If you share a **built Docker image** with others, it contains FFmpeg, so that image as a whole must be
  distributed under the terms of the GPL-3.0, and the NVIDIA base image's terms also apply. Sharing only this
  source folder does not involve those terms.
- Speaker identification uses the TitaNet-small model by NVIDIA, licensed under
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
