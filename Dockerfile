FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/workspace/checkpoints/torch_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev git \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN which python && python --version | grep -q "3.12"

RUN pip install --upgrade pip
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
RUN pip install torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.11.0+cu126.html

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

RUN pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless \
    ; pip install opencv-contrib-python-headless
RUN python -c "import cv2; assert hasattr(cv2, 'optflow'), 'cv2.optflow missing'"

WORKDIR /workspace
COPY . /workspace

CMD ["bash"]