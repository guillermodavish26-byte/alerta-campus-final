"""Entrenamiento/evaluación de intenciones para Alerta Campus.

Python 3.10+. Ejecutar: python modelo_textual.py
Preprocesamiento reproducible: NLTK, stopwords declaradas aquí, SnowballStemmer.
"""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path

import nltk
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "datos_intenciones.csv"
MODEL_PATH = ROOT / "modelo_intenciones.joblib"
METRICS_PATH = ROOT / "metricas_texto.json"
CLASSES = ["saludo", "emergencia", "extorsion", "reporte", "prevencion",
           "apoyo", "privacidad", "despedida", "consulta_visual"]
STOPWORDS_ES = set("a al algo algunas algunos ante antes como con contra cual cuando de del desde donde durante e el ella ellas ellos en entre era erais eran eras es esa esas ese eso esos esta estaba estaban estado estamos estan estar estas este esto estos fue fueron ha habia han hasta hay la las le les lo los mas me mi mis mucha muchas mucho muchos muy nada ni nos o os otra otras otro otros para pero poco por porque que quien se sea sean ser si sobre son su sus te tiene tienen toda todas todo todos tu tus u un una unas uno unos y ya aqui alli ahora mismo".split())
STEMMER = SnowballStemmer("spanish")

def normalizar_tokenizar(texto: str) -> list[str]:
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return [t for t in wordpunct_tokenize(texto) if re.search(r"[a-z0-9]", t)]

def preprocesar(texto: str) -> list[str]:
    """Tokeniza, normaliza, quita stopwords y aplica stemming en español."""
    tokens = normalizar_tokenizar(texto)
    return [STEMMER.stem(t) for t in tokens if t not in STOPWORDS_ES and len(t) > 1]

def cargar_datos():
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or set(r["intencion"] for r in rows) != set(CLASSES):
        raise ValueError("El CSV debe incluir ejemplos de cada intención definida")
    return [r["texto"] for r in rows], [r["intencion"] for r in rows]

def construir_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(tokenizer=preprocesar, preprocessor=None,
                                  token_pattern=None, lowercase=False,
                                  ngram_range=(1, 2), sublinear_tf=True)),
        ("clasificador", MultinomialNB(alpha=0.35)),
    ])

def entrenar_y_evaluar():
    X, y = cargar_datos()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    modelo = construir_pipeline()
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_test, pred, labels=CLASSES, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, pred, labels=CLASSES)
    report = classification_report(y_test, pred, labels=CLASSES,
                                   output_dict=True, zero_division=0)
    metrics = {
        "n_total": len(X), "n_train": len(X_train), "n_test": len(X_test),
        "random_state": 42, "test_size": 0.25,
        "labels": CLASSES, "accuracy": float(accuracy),
        "precision_macro": float(p), "recall_macro": float(r),
        "f1_macro": float(f1), "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "note": "Métricas de un holdout estratificado de frases curadas; no estiman desempeño en producción."
    }
    joblib.dump(modelo, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return modelo, metrics, y_test, pred

def main():
    modelo, m, y_test, pred = entrenar_y_evaluar()
    print(f"NLTK={nltk.__version__}; ejemplos={m['n_total']}; train={m['n_train']}; test={m['n_test']}")
    print(f"Accuracy={m['accuracy']:.3f}  Precision macro={m['precision_macro']:.3f}  "
          f"Recall macro={m['recall_macro']:.3f}  F1 macro={m['f1_macro']:.3f}")
    print("Etiquetas:", CLASSES)
    print("Matriz de confusión (filas=real, columnas=predicción):")
    print(m["confusion_matrix"])
    print(classification_report(y_test, pred, labels=CLASSES, zero_division=0))
    for query in ["Me siento en peligro, necesito auxilio", "¿Esta imagen se ve oscura?"]:
        print(query, "->", modelo.predict([query])[0])

if __name__ == "__main__":
    main()
