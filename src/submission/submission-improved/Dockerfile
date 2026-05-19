FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

LABEL maintainer="MAMA-SYNTH Team"
LABEL description="Improved GAN submission — subtraction target + mask conditioning + TTA"

WORKDIR /opt/app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Python deps (torch/torchvision already in base image)
COPY src/submission/submission-improved/requirements.txt /opt/app/requirements.txt
RUN pip install --no-cache-dir -r /opt/app/requirements.txt

# Shared model code (generator architecture + no training deps)
COPY src/models/ /opt/app/src/models/

# Inference entry point
COPY src/submission/submission-improved/inference.py /opt/app/inference.py

# Pre-trained weights and config (populated by export_weights.py before docker build)
COPY src/submission/submission-improved/models/ /opt/app/models/

RUN mkdir -p /input /output

ENTRYPOINT ["python", "/opt/app/inference.py"]
