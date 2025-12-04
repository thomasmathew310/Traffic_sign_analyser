# Use a Python base image
FROM python:3.11-slim

# Avoid Python writing .pyc files & using buffered stdout
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies (for OpenCV, etc.)
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*


# Set workdir inside container
WORKDIR /app

# Copy requirements first (for caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and model into the image
COPY src/ ./src
COPY models/ ./models

# Expose port 8000 (FastAPI/uvicorn)
EXPOSE 8000

# Set working directory to src so "api.py" is here
WORKDIR /app/src

# Start the FastAPI app with uvicorn
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
