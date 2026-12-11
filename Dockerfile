# CUDA 12.8: required by the sherpa-onnx GPU build (it fails to load on 12.6 and silently falls back to CPU)
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-pip curl bzip2 ca-certificates libasound2t64 \
 && rm -rf /var/lib/apt/lists/*

# Speaker diarization models (sherpa-onnx): pyannote segmentation 3.0 + NeMo TitaNet speaker embeddings
ARG SHERPA=https://github.com/k2-fsa/sherpa-onnx/releases/download
RUN mkdir -p /models/diarization && cd /models/diarization \
 && curl -fsSL $SHERPA/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 | tar xj \
 && mv sherpa-onnx-pyannote-segmentation-3-0/model.onnx segmentation.onnx \
 && rm -rf sherpa-onnx-pyannote-segmentation-3-0 \
 && curl -fsSL -o embedding.onnx $SHERPA/speaker-recongition-models/nemo_en_titanet_small.onnx

WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app.py .
COPY static ./static

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
