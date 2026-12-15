# Food Freshness Analyzer


Upload a photo of an apple, banana or orange and get **Fresh / Aging / Spoiled**, with the dark (bruised or rotting) patches highlighted.

This is a learning project. Every file is commented so you can read it top to bottom and understand why each step exists, not just what it does.

![Demo: a rotten orange classified as Spoiled, dark spots in red](docs/demo.png)

**🔗 Live demo:** https://food-freshness-analyzer-1-aooh.onrender.com
*(Free hosting: the first analysis may take up to a minute while the server wakes up.)*

## How it fits together

```
 React (Vite)                Flask API                         
 ┌──────────────┐  POST     ┌─────────────────────────────────────────────┐
 │ drop a photo │ ───────▶  │ app.py  /api/analyze                        │
 │ result card  │ ◀───────  │   ├─ decode + resize (OpenCV)               │
 │ red overlay  │   JSON    │   ├─ classifier.py ── TFLite MobileNetV2 ──▶ Fresh/Aging/Spoiled
 └──────────────┘           │   └─ darkspot.py ─ctypes─▶ libdarkspot.so  │
                            │                           (C++ / OpenCV)    │
                            └─────────────────────────────────────────────┘
```

| Piece | File | What it teaches |
|---|---|---|
| C++ dark-spot detector | `backend/cpp/darkspot.cpp` | OpenCV in C++: HSV, Otsu thresholding, morphology, connected components |
| Python ↔ C++ bridge | `backend/freshness/darkspot.py` | `ctypes`, C structs, passing NumPy buffers to native code without copying |
| Data prep | `backend/ml/prepare_data.py` | Turning a detection dataset into a classification one; splitting without leakage |
| Training | `backend/ml/train.py` | Transfer learning in 2 phases, augmentation, class weights, TFLite export |
| Inference | `backend/freshness/classifier.py` | Running a TFLite model; a fallback when there's no model |
| API | `backend/app.py` | Flask uploads, input validation, size limits, locked-down CORS |
| Frontend | `frontend/src/App.jsx` | File drop + upload, cancelling stale requests, cleaning up object URLs |
| Tests | `backend/tests/` | Testing image code with synthetic images; testing an API with Flask's client |

## Results

Trained on the [Fruit-freshness-detection-dataset](https://github.com/zijianchen98/Fruit-freshness-detection-dataset) (Apache-2.0). It has 3,202 photos; each fruit in a photo is labelled fresh / normal / rotten. Cropping every labelled fruit gives 7,087 images. The split is 80/10/10 **by photo**.

| | Test accuracy (696 crops) |
|---|---|
| Keras model | 98.6% |
| TFLite model (int8 weights, 2.5 MB) | 98.0% |
| Dark-spot heuristic alone (no model) | 57.5% |

Per class (Keras): Fresh 97% precision / 99% recall, Aging 99% / 98%, Spoiled 100% / 99%. The full confusion matrix is in `backend/models/metrics.json`. Inference takes about 11 ms per image on 2 CPU cores.

**Don't trust 98% too much.** The dataset was shot in a small number of sessions, often with the same fruit photographed several times and with augmented copies (rotated, with black corners). Even with a by-photo split, test images look a lot like training images. On your own phone photos, in your kitchen light, expect noticeably worse results. Testing this is exercise 1 below.

The heuristic number is the interesting lesson. A hand-written rule ("how much of the fruit is dark?") gets about 58%, while the learned model gets about 98%. Rot is a texture, a colour shift and a shape change, not just darkness.

## Run it

You need Python 3.10+, Node 18+, CMake, a C++17 compiler and OpenCV's C++ headers.

- Ubuntu/Debian: `sudo apt install cmake g++ libopencv-dev`
- macOS: `brew install cmake opencv`

```bash
# 1. Build the C++ module (creates backend/freshness/lib/libdarkspot.so)
cd backend
cmake -S cpp -B cpp/build && cmake --build cpp/build

# 2. Python deps and tests
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest

# 3. Start the API (uses models/freshness.tflite, which is included)
flask --app app run --port 5000

# 4. In a second terminal, start the frontend
cd frontend
npm install
npm run dev          # http://localhost:5173
```

## Retrain the model yourself

```bash
cd backend
pip install -r requirements-train.txt
git clone --depth 1 https://github.com/zijianchen98/Fruit-freshness-detection-dataset raw
python ml/prepare_data.py --src raw --out data
python ml/train.py --data data --out models
```

On a laptop CPU this takes about 25 minutes: roughly 20 for phase 1 and 5 for fine-tuning. The model reached 97.6% validation accuracy after phase 1 and 98.4% after fine-tuning.

## Deploy

- **Backend:** `backend/Dockerfile` builds the C++ module and runs gunicorn. It works on Railway, Render or Fly.io. Set `ALLOWED_ORIGINS` to your frontend URL.
- **Frontend:** deploy `frontend/` to Vercel or Netlify and set `VITE_API_URL` to your backend URL.


## Layout

```
backend/
  app.py                 Flask API
  freshness/             classifier + ctypes wrapper (lib/ holds the built .so)
  cpp/                   darkspot.cpp + CMakeLists.txt
  ml/                    prepare_data.py, train.py
  models/                freshness.tflite, labels.json, metrics.json
  tests/                 pytest: C++ module + API
  Dockerfile
frontend/
  src/                   App.jsx, ResultCard.jsx, api.js, styles.css
```



## Credits

The dataset is by zijianchen98, under the Apache-2.0 licence. The MobileNetV2 ImageNet weights come from Keras Applications.
