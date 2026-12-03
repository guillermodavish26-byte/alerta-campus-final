"""Transfer learning ResNet50 para descriptor visual día/noche de BDD100K.

Pensado para Google Colab con GPU. BDD100K no se redistribuye con este proyecto;
el usuario descarga las imágenes/anotaciones en el portal oficial y acepta sus términos.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
import matplotlib.pyplot as plt

IMG_SIZE = (224, 224)
CLASS_NAMES = ["dia", "noche"]
LABEL_TO_ID = {"daytime": 0, "night": 1}
MAX_TRAIN_PER_CLASS = 1200
MAX_VAL_PER_CLASS = 250
MAX_TEST_PER_CLASS = 500
BATCH_SIZE = 32
SEED = 42

def _read_annotations(path: Path, split: str, images_root: Path) -> pd.DataFrame:
    annotations = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in annotations:
        tod = (item.get("attributes") or {}).get("timeofday")
        if tod not in LABEL_TO_ID:
            continue  # se excluyen dawn/dusk y undefined
        name = item.get("name", "")
        image_path = images_root / split / name
        if image_path.is_file():
            rows.append({"path": str(image_path), "label": LABEL_TO_ID[tod],
                         "split_origen": split, "nombre": name})
    return pd.DataFrame(rows)

def preparar_splits(bdd_root: str | Path):
    """Usa train para train/val y el split oficial val como prueba final."""
    root = Path(bdd_root)
    labels_root = root / "labels"
    images_root = root / "images" / "100k"
    train_json = labels_root / "bdd100k_labels_images_train.json"
    val_json = labels_root / "bdd100k_labels_images_val.json"
    for p in (train_json, val_json):
        if not p.is_file():
            raise FileNotFoundError(f"No se encontró {p}")
    train_all = _read_annotations(train_json, "train", images_root)
    test_all = _read_annotations(val_json, "val", images_root)
    if train_all.empty or test_all.empty:
        raise ValueError("No se encontraron imágenes daytime/night con las rutas esperadas")
    train_pool, val_pool = train_test_split(
        train_all, test_size=0.2, random_state=SEED,
        stratify=train_all["label"])
    def balanced(df, limit):
        pieces = [group.sample(n=min(limit, len(group)), random_state=SEED)
                  for _, group in df.groupby("label")]
        return pd.concat(pieces, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    train_df = balanced(train_pool, MAX_TRAIN_PER_CLASS)
    val_df = balanced(val_pool, MAX_VAL_PER_CLASS)
    test_df = balanced(test_all, MAX_TEST_PER_CLASS)
    return train_df, val_df, test_df

def _decode(path, label):
    raw = tf.io.read_file(path)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    return image, tf.cast(label, tf.int32)

def _dataset(frame, training=False):
    ds = tf.data.Dataset.from_tensor_slices((frame["path"].values,
                                              frame["label"].values))
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    return ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def construir_resnet50():
    base = tf.keras.applications.ResNet50(weights="imagenet", include_top=False,
                                          input_shape=(*IMG_SIZE, 3))
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.applications.resnet50.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model, base

def entrenar_evaluar(bdd_root: str | Path, output_dir: str | Path = "salidas_visual"):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    train_df, val_df, test_df = preparar_splits(bdd_root)
    for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        df.to_csv(out / f"{name}_manifest.csv", index=False)
        print(name, df["label"].value_counts().sort_index().to_dict())
    model, base = construir_resnet50()
    callbacks_head = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                       restore_best_weights=True)]
    history_head = model.fit(_dataset(train_df, True), validation_data=_dataset(val_df),
                             epochs=8, callbacks=callbacks_head, verbose=1)
    # Ajuste fino conservador de las últimas capas; BatchNorm se mantiene congelado.
    base.trainable = True
    for layer in base.layers[:-30]: layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization): layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks_fine = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                       restore_best_weights=True)]
    history_fine = model.fit(_dataset(train_df, True), validation_data=_dataset(val_df),
                             epochs=5, callbacks=callbacks_fine, verbose=1)
    probs = model.predict(_dataset(test_df), verbose=0)
    y_true = test_df["label"].to_numpy()
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred)),
               "precision_macro": float(precision), "recall_macro": float(recall),
               "f1_macro": float(f1), "labels": CLASS_NAMES,
               "confusion_matrix": cm.tolist(), "n_train": len(train_df),
               "n_validation": len(val_df), "n_test": len(test_df),
               "source": "BDD100K; daytime vs night; dawn/dusk/undefined excluded",
               "warning": "Describes image illumination only; not a safety assessment."}
    (out / "metricas_visual.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    model.save(out / "resnet50_iluminacion.keras")
    (out / "etiquetas.json").write_text(json.dumps({"0":"día","1":"noche"}, ensure_ascii=False), encoding="utf-8")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    print("Matriz (filas=real, columnas=predicción):\n", cm)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    plt.figure(figsize=(5,4)); plt.imshow(cm, cmap="Greens"); plt.colorbar()
    plt.xticks([0,1], CLASS_NAMES); plt.yticks([0,1], CLASS_NAMES)
    plt.xlabel("Predicción"); plt.ylabel("Etiqueta real"); plt.title("Matriz de confusión - ResNet50")
    for i in range(2):
        for j in range(2): plt.text(j,i,str(cm[i,j]),ha="center",va="center")
    plt.tight_layout(); plt.savefig(out / "matriz_confusion_visual.png", dpi=180); plt.close()
    return model, metrics

def predecir_iluminacion(model, image_path: str | Path, umbral: float = .60):
    img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
    arr = tf.keras.utils.img_to_array(img)[None, ...]
    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs)); confidence = float(probs[idx])
    if confidence < umbral:
        return {"label": "incierto", "confidence": confidence,
                "message": "No puedo describir la iluminación con suficiente confianza."}
    label = CLASS_NAMES[idx]
    return {"label": label, "confidence": confidence,
            "message": f"La imagen se parece más a la categoría de iluminación {label}. Esto no indica si el lugar es seguro."}
