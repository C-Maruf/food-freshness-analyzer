"""Fine-tune MobileNetV2 to classify fruit as Fresh / Aging / Spoiled, then
export a TensorFlow Lite model for the Flask backend.

Two phases (standard transfer learning):
  1. Freeze the ImageNet-pretrained backbone and train only a small new head.
     The backbone already knows edges, textures and colours; the head learns
     which of those mean "rotten".
  2. Unfreeze the top of the backbone and train a few more epochs with a much
     lower learning rate so those layers adapt to fruit without forgetting.

Usage:
    python ml/train.py --data data --out models
    python ml/train.py --data data --out models --weights path/to/mobilenet_v2_no_top.h5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

CLASSES = ["Fresh", "Aging", "Spoiled"]
IMG = 224


def load_split(root: Path, split: str, batch: int, shuffle: bool) -> tf.data.Dataset:
    # image_dataset_from_directory reshuffles every epoch when shuffle=True.
    return tf.keras.utils.image_dataset_from_directory(
        root / split, class_names=CLASSES, image_size=(IMG, IMG), batch_size=batch,
        shuffle=shuffle, seed=42, label_mode="int",
    ).prefetch(tf.data.AUTOTUNE)


def build_model(weights: str) -> tuple[tf.keras.Model, tf.keras.Model]:
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG, IMG, 3), include_top=False, weights=None if weights != "imagenet" else "imagenet")
    if weights != "imagenet":
        base.load_weights(weights)
    base.trainable = False

    # Input is raw RGB 0..255. Augmentation runs only during training;
    # Rescaling maps pixels to [-1, 1], which is what MobileNetV2 expects.
    # Keeping preprocessing inside the model means the server can't get it wrong.
    inp = tf.keras.Input((IMG, IMG, 3))
    x = tf.keras.layers.RandomFlip("horizontal_and_vertical")(inp)
    x = tf.keras.layers.RandomRotation(0.1)(x)
    x = tf.keras.layers.RandomZoom(0.15)(x)
    x = tf.keras.layers.RandomContrast(0.15)(x)
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)
    x = base(x, training=False)  # keep BatchNorm in inference mode even when fine-tuning
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    return tf.keras.Model(inp, out), base


def class_weights(root: Path) -> dict[int, float]:
    # The dataset has more "Aging" than "Spoiled" crops; weighting stops the
    # model from just predicting the common class.
    counts = np.array([len(list((root / "train" / c).glob("*.jpg"))) for c in CLASSES], dtype=float)
    w = counts.sum() / (len(CLASSES) * counts)
    return {i: float(v) for i, v in enumerate(w)}


def evaluate(model: tf.keras.Model, ds: tf.data.Dataset) -> dict:
    y_true, y_pred = [], []
    for x, y in ds:
        y_true.extend(y.numpy().tolist())
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1).tolist())
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        prec = tp / max(1, cm[:, i].sum())
        rec = tp / max(1, cm[i, :].sum())
        per_class[c] = {"precision": round(float(prec), 3), "recall": round(float(rec), 3),
                        "support": int(cm[i, :].sum())}
    return {"accuracy": round(float((y_true == y_pred).mean()), 4),
            "per_class": per_class, "confusion_matrix": cm.tolist(),
            "confusion_matrix_note": "rows = true class, columns = predicted, order " + ", ".join(CLASSES)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models")
    ap.add_argument("--weights", default="imagenet", help="'imagenet' or path to a no-top .h5 file")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--head-epochs", type=int, default=8)
    ap.add_argument("--finetune-epochs", type=int, default=4)
    ap.add_argument("--unfreeze", type=int, default=30, help="how many top backbone layers to fine-tune")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    train = load_split(data, "train", args.batch, True)
    val = load_split(data, "val", args.batch, False)
    test = load_split(data, "test", args.batch, False)
    cw = class_weights(data)
    print("class weights:", cw)

    model, base = build_model(args.weights)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)

    # Phase 1: head only
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train, validation_data=val, epochs=args.head_epochs, class_weight=cw, callbacks=[stop])

    # Phase 2: fine-tune the top of the backbone
    h2 = None
    if args.finetune_epochs > 0:
        base.trainable = True
        for layer in base.layers[:-args.unfreeze]:
            layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(train, validation_data=val, epochs=args.finetune_epochs, class_weight=cw, callbacks=[stop])

    metrics = {"test": evaluate(model, test),
               "history": {"head": h1.history, "finetune": h2.history if h2 else None}}
    model.save(out / "freshness.keras")

    # Export to TFLite with dynamic-range quantization (weights stored as int8):
    # ~4x smaller file, faster on CPU, usually <1% accuracy change.
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    (out / "freshness.tflite").write_bytes(conv.convert())
    (out / "labels.json").write_text(json.dumps(CLASSES))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
