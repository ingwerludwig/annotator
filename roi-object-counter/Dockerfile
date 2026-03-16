FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Install PyTorch 2.8 with CUDA 12.8 for Blackwell (RTX 5090) support
RUN pip install --no-cache-dir \
    torch==2.8.0+cu128 \
    torchvision==0.23.0+cu128 \
    torchaudio==2.8.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

# Install other Python dependencies
COPY requirements_docker.txt /app/requirements_docker.txt
RUN pip install --no-cache-dir -r requirements_docker.txt

# Copy application code
COPY . /app

EXPOSE 80

CMD ["uvicorn", "server:app", "--host=0.0.0.0", "--port=80"]
