# STAR-Net / GAT-LSTM (H100)
# Hopper needs CUDA 12.x + PyTorch 2.x (sm_90). Do not use the old cu113 / torch 1.10 image.
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GCNLSTM_ROOT=/workspace \
    PYTHONPATH=/workspace:/workspace/experiment/tsipn_suite:/workspace/experiment/tsipn_suite/scripts \
    PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /workspace
WORKDIR /workspace

CMD ["bash", "/workspace/scripts/acp_quick.sh"]
