"""Combines the TFLite model and the C++ dark-spot module into one result.

The model makes the decision. The dark-spot analysis is shown alongside it as
evidence you can see (the red overlay in the UI), and it is the fallback when
no trained model file is present, so the app still runs before you train.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import darkspot

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
IMG = 224

# Fallback thresholds on dark-spot coverage, grid-searched on the validation
# set. Alone they only get ~60% accuracy vs ~98% for the model (see README).
HEURISTIC_AGING = 0.005
HEURISTIC_SPOILED = 0.085


def _load_interpreter(path: Path):
    """Prefer the small LiteRT runtime; fall back to full TensorFlow."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # pip install ai-edge-litert
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_path=str(path), num_threads=os.cpu_count() or 1)
    interp.allocate_tensors()
    return interp


@dataclass
class Result:
    label: str
    confidence: float
    probabilities: dict[str, float]
    mode: str  # "model" or "heuristic"
    dark_spots: darkspot.DarkSpots
    notes: list[str] = field(default_factory=list)


class FreshnessClassifier:
    def __init__(self, model_dir: Path = MODEL_DIR):
        model_path = model_dir / "freshness.tflite"
        labels_path = model_dir / "labels.json"
        self.labels = ["Fresh", "Aging", "Spoiled"]
        self.interp = None
        if model_path.exists():
            self.interp = _load_interpreter(model_path)
            if labels_path.exists():
                self.labels = json.loads(labels_path.read_text())
            self._in = self.interp.get_input_details()[0]
            self._out = self.interp.get_output_details()[0]

    @property
    def mode(self) -> str:
        return "model" if self.interp else "heuristic"

    def _predict_model(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32)
        # No /255 here: the model's first layer does its own scaling.
        self.interp.set_tensor(self._in["index"], x[None, ...])
        self.interp.invoke()
        return self.interp.get_tensor(self._out["index"])[0]

    def _predict_heuristic(self, spots: darkspot.DarkSpots) -> np.ndarray:
        r = spots.ratio
        if r < HEURISTIC_AGING:
            return np.array([0.7, 0.2, 0.1])
        if r < HEURISTIC_SPOILED:
            return np.array([0.2, 0.6, 0.2])
        return np.array([0.1, 0.2, 0.7])

    def analyze(self, bgr: np.ndarray) -> Result:
        spots = darkspot.analyze(bgr)
        notes = []
        if self.interp:
            probs = self._predict_model(bgr)
        else:
            probs = self._predict_heuristic(spots)
            notes.append("No trained model found; result is a rough guess from dark-spot coverage only.")
        i = int(np.argmax(probs))
        if probs[i] < 0.5:
            notes.append("Low confidence: the model is unsure between classes.")
        return Result(
            label=self.labels[i],
            confidence=float(probs[i]),
            probabilities={l: round(float(p), 4) for l, p in zip(self.labels, probs)},
            mode=self.mode,
            dark_spots=spots,
            notes=notes,
        )


def overlay(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tint dark spots red and dim the background, for the UI."""
    out = bgr.copy()
    out[mask == 0] = (out[mask == 0] * 0.45).astype(np.uint8)
    red = np.zeros_like(bgr)
    red[:] = (40, 40, 230)
    spot = mask == 2
    out[spot] = cv2.addWeighted(bgr, 0.35, red, 0.65, 0)[spot]
    return out
