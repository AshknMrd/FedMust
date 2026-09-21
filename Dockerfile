# syntax=docker/dockerfile:1

FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    PYTHONPATH=/workspaces

WORKDIR /workspaces

COPY requirements.txt .
RUN python -m pip install --upgrade pip
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .

VOLUME ["/workspaces/Dataset", "/workspaces/Runs"]

# Start an interactive shell by default. This prevents a long experiment from
# starting accidentally; run `bash run_script.sh` when the mounts are ready.
CMD ["bash"]
