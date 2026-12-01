"""Benchmark fitted SVM configurations without GridSearch or shared pipeline cache.

Each trial runs in a fresh Python process. Timings include text preprocessing,
TF-IDF, optional mRMR, and SVM, but exclude Python startup, CSV loading, and
artifact loading. The locked test labels are used only to verify predictions.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_INPUT = ROOT / "data" / "processed" / "comments_labeled.csv"
DEFAULT_REPORT = ROOT / "reports" / "training_report.json"
DEFAULT_OUTPUT = ROOT / "reports" / "model_efficiency_benchmark.json"
MODEL_FILES = {
    "SVM tanpa mRMR": ROOT / "artifacts" / "svm_baseline.joblib",
    "SVM + mRMR": ROOT / "artifacts" / "svm_mrmr.joblib",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", choices=MODEL_FILES, help=argparse.SUPPRESS)
    return parser.parse_args()


def load_locked_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    required = {"text", "label_final", "split", "nomor_baris_sumber"}
    if missing := required - set(data.columns):
        raise ValueError(f"Kolom wajib tidak tersedia: {sorted(missing)}")
    if set(data["split"]) != {"train", "test"}:
        raise ValueError("Split harus berisi train dan test saja.")
    train = data.loc[data["split"].eq("train")]
    test = data.loc[data["split"].eq("test")]
    if set(train["nomor_baris_sumber"]) & set(test["nomor_baris_sumber"]):
        raise ValueError("ID train dan test beririsan.")
    return train, test


def run_worker(name: str, input_path: Path) -> dict:
    train, test = load_locked_data(input_path)
    artifact = joblib.load(MODEL_FILES[name])
    model = clone(artifact).set_params(memory=None)

    started = time.perf_counter()
    model.fit(train["text"], train["label_final"])
    fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    predictions = model.predict(test["text"])
    predict_seconds = time.perf_counter() - started

    feature_count = (
        int(model.named_steps["mrmr"].get_support(indices=True).size)
        if "mrmr" in model.named_steps
        else int(len(model.named_steps["tfidf"].vocabulary_))
    )
    return {
        "model": name,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "test_macro_f1": float(f1_score(test["label_final"], predictions, average="macro")),
        "feature_count": feature_count,
        "model_size_bytes": MODEL_FILES[name].stat().st_size,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }


def summary(values: list[float]) -> dict:
    return {
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "samples": values,
    }


def run_benchmark(args: argparse.Namespace) -> dict:
    if args.repeats < 2:
        raise ValueError("Gunakan setidaknya dua pengulangan agar median bermakna.")
    train, test = load_locked_data(args.input.resolve())
    training_report = json.loads(args.report.read_text(encoding="utf-8"))
    if len(train) != training_report["train_rows"] or len(test) != training_report["test_rows"]:
        raise ValueError("Ukuran split tidak cocok dengan laporan training.")
    reference_scores = {item["model"]: item["test_macro_f1"] for item in training_report["results"]}
    trials: dict[str, list[dict]] = {name: [] for name in MODEL_FILES}

    for repetition in range(args.repeats):
        names = list(MODEL_FILES)
        if repetition % 2:
            names.reverse()
        for name in names:
            command = [
                sys.executable, str(Path(__file__).resolve()), "--worker", name,
                "--input", str(args.input.resolve()),
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=True)
            trial = json.loads(completed.stdout)
            if abs(trial["test_macro_f1"] - reference_scores[name]) > 1e-9:
                raise RuntimeError(f"Prediksi {name} berbeda dari laporan training.")
            trials[name].append(trial)
            print(
                f"{repetition + 1}/{args.repeats} {name}: "
                f"fit={trial['fit_seconds']:.2f}s, "
                f"predict={trial['predict_seconds']:.2f}s",
                flush=True,
            )

    models = []
    for name, rows in trials.items():
        models.append({
            "model": name,
            "feature_count": rows[0]["feature_count"],
            "model_size_bytes": rows[0]["model_size_bytes"],
            "test_macro_f1_verified": rows[0]["test_macro_f1"],
            "fit_seconds": summary([row["fit_seconds"] for row in rows]),
            "predict_seconds": summary([row["predict_seconds"] for row in rows]),
        })
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": (
            "Fresh Python process per trial; clone selected pipeline; disable joblib "
            "pipeline cache; fit on locked train split; predict locked test split. "
            "Times include preprocessing, TF-IDF, optional mRMR, and SVM, "
            "but exclude process startup, data/artifact loading, and GridSearch."
        ),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "repeats": args.repeats,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    return result


def main() -> None:
    args = parse_args()
    if args.worker:
        print(json.dumps(run_worker(args.worker, args.input.resolve()), ensure_ascii=False))
    else:
        result = run_benchmark(args)
        print(f"Laporan benchmark: {args.output.resolve()}")
        for model in result["models"]:
            print(
                f"{model['model']}: fitur={model['feature_count']}, "
                f"fit median={model['fit_seconds']['median']:.2f}s, "
                f"predict median={model['predict_seconds']['median']:.2f}s"
            )


if __name__ == "__main__":
    main()
