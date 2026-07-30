# Using python:3.11-slim rather than matching the host's Python version.
# This is deliberate: containerising decouples the app from host-machine
# quirks entirely (see README Section 6.2 — the Windows dev environment hit
# real dependency-resolution issues on Python 3.14, since torch/transformers
# target more established Python versions). The container gets its own
# clean, predictable environment regardless of what's installed on the host.
FROM python:3.11-slim

WORKDIR /app

# Install CPU-only torch explicitly, before the rest of requirements.txt.
# The default PyPI torch wheel bundles CUDA support (~800MB+) that's
# useless in a container with no GPU access — the CPU-only wheel is a
# fraction of the size and this is standard practice for CPU-serving
# containers. transformers/fastapi/etc. are then installed from
# requirements.txt as normal; pip sees torch is already satisfied and
# skips reinstalling it.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code only — NOT models/. Model weights are mounted as a volume at
# runtime (see docker-compose.yml), not baked into the image. Keeps the
# image small and fast to rebuild, and lets you swap model checkpoints
# without touching the image at all.
COPY app/ ./app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
