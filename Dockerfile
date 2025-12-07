# Laptop Price Predictor - Dockerfile
# This Dockerfile creates a containerized version of the Streamlit app

# Use Python 3.11 slim image as base
FROM python:3.11-slim

# Set working directory inside container
WORKDIR /app

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Copy requirements file first (for better Docker layer caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy all project files to container
COPY . .

# Expose Streamlit's default port
EXPOSE 8501

# Health check to ensure app is running
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import streamlit; import requests; requests.get('http://localhost:8501/_stcore/health')" || exit 1

# Run Streamlit app
# --server.address=0.0.0.0 makes it accessible from outside the container
# --server.port=8501 specifies the port
# --server.headless=true runs without browser
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

