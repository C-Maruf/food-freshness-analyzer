# Builds the C++ module and runs the API with gunicorn.
# Works on Railway, Render, Fly.io or anything that runs a Dockerfile.
# (Single stage for simplicity. A multi-stage build would make the image
# smaller; that's a good exercise once everything works.)

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
      g++ cmake make libopencv-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
ENV PORT=8000
CMD gunicorn -w 2 -b 0.0.0.0:$PORT app:app
