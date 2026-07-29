FROM pytorch/pytorch:2.3.1-cuda11.8-cudnn8-runtime

WORKDIR /workspace/TLplus

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m pip install --upgrade pip &&\
    python -m pip install "numpy<2" tqdm pandas

COPY . .

CMD ["bash"]