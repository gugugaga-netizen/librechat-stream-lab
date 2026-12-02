FROM python:3.12-slim

WORKDIR /work

# torch CPU 版（约 200MB，避免拉 CUDA 依赖）；其余走清华 PyPI 镜像
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    transformers sentencepiece safetensors "huggingface_hub" numpy

COPY nemo_server.py /work/nemo_server.py

# HF 走国内镜像；缓存目录挂载为卷，避免重复下载
ENV HF_ENDPOINT=https://hf-mirror.com
ENV HF_HOME=/work/hf-cache
ENV TOKENIZERS_PARALLELISM=false

EXPOSE 8002
CMD ["python", "-u", "nemo_server.py"]
