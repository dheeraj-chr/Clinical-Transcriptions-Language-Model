"""Command-line demo: run the saved models on clinical notes (same idea as notebook Section 7).

Run from the repo root:

    python demo.py                              # best model of each family on the 10 sample notes
    python demo.py --all                        # all 12 models
    python demo.py --models bio_clinicalbert_head_tail attention_bilstm_head_256
    python demo.py --models baseline_bilstm     # a family id means its best model
    python demo.py --no-headers                 # strip 'SUBJECTIVE:'-style headers first
    python demo.py --text "Patient has chest pain radiating to the left arm."
    python demo.py --file note.txt --models bio_clinicalbert
"""

import argparse
import sys

from app.predictor import (
    BEST_MODEL_IDS,
    FAMILY_ALIASES,
    MODEL_REGISTRY,
    MedicalSpecialtyPredictor,
    ensure_nltk_resources,
    resolve_model_id,
)
from app.sample_notes import IN_SCOPE, OUT_OF_SCOPE_LABELS, SAMPLES, strip_headers


def load_models(model_ids):
    """Load each requested model, skipping (and reporting) any that fail.

    Returns:
        dict of model id -> MedicalSpecialtyPredictor for the models that loaded.
    """
    loaded = {}

    for model_id in model_ids:
        try:
            loaded[model_id] = MedicalSpecialtyPredictor(model_id)
            print(f"[loaded] {model_id}")
        except Exception as exc:
            print(f"[skip]   {model_id}: {exc}")

    print()
    return loaded


def run_single_text(text, loaded):
    """Print every loaded model's top 3 predictions for one text."""
    print(f"Text: {text[:120]}{'...' if len(text) > 120 else ''}\n")

    for model_id, predictor in loaded.items():
        result = predictor.predict(text)
        label = MODEL_REGISTRY[model_id]["label"]
        if MODEL_REGISTRY[model_id]["best_in_family"]:
            label = f"★ {label}"

        print(f"{label}")
        for rank, top in enumerate(result["top_predictions"], start=1):
            print(f"   {rank}. {top['specialty']:<30} {top['confidence']:6.1%}")
        print()


def run_samples(loaded, remove_headers):
    """Classify the synthetic sample notes with every loaded model and print per-model accuracy.

    Args:
        loaded: dict of model id -> MedicalSpecialtyPredictor.
        remove_headers: strip ALL-CAPS section headers before predicting.
    """
    summary = []

    for model_id, predictor in loaded.items():
        label = MODEL_REGISTRY[model_id]["label"]
        if MODEL_REGISTRY[model_id]["best_in_family"]:
            label = f"★ {label}"

        print("=" * 78)
        print(label)
        print("=" * 78)

        correct = 0

        for sample in SAMPLES:
            text = strip_headers(sample["text"]) if remove_headers else sample["text"]
            result = predictor.predict(text)
            predicted = result["predicted_specialty"]

            if sample["label"] in OUT_OF_SCOPE_LABELS:
                mark = "-"  # no trained class to compare against
                note = f"(out of scope: true = {sample['label']})"
            elif predicted == sample["label"]:
                mark, note = "✓", ""
                correct += 1
            else:
                mark, note = "✗", f"(true = {sample['label']})"

            print(
                f"{sample['id']:>2} {mark} {predicted:<28} "
                f"{result['confidence']:6.1%}  {note}"
            )

        accuracy = correct / len(IN_SCOPE)
        print(f"\nAccuracy on in-scope samples: {correct}/{len(IN_SCOPE)} ({accuracy:.0%})\n")

        summary.append((label, correct, accuracy))

    print("=" * 78)
    print("SUMMARY" + ("  (headers removed)" if remove_headers else ""))
    print("=" * 78)

    for label, correct, accuracy in sorted(summary, key=lambda row: -row[2]):
        print(f"{label:<45} {correct}/{len(IN_SCOPE)}  {accuracy:5.0%}")


def main():
    """Parse the command line, load the models and run the demo."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_REGISTRY) + list(FAMILY_ALIASES),
                        help="model or family ids to run (default: the best model of each family)")
    parser.add_argument("--all", action="store_true", help="run all enabled models")
    parser.add_argument("--text", help="classify this text instead of the sample notes")
    parser.add_argument("--file", help="classify the contents of this text file")
    parser.add_argument("--no-headers", action="store_true",
                        help="strip ALL-CAPS section headers before predicting")
    args = parser.parse_args()

    ensure_nltk_resources()

    if args.all:
        model_ids = [mid for mid, spec in MODEL_REGISTRY.items() if spec["enabled"]]
    elif args.models:
        model_ids = list(dict.fromkeys(resolve_model_id(name) for name in args.models))
    else:
        model_ids = BEST_MODEL_IDS

    loaded = load_models(model_ids)

    if not loaded:
        sys.exit("No models could be loaded. Check that the model files are in models/.")

    text = args.text
    if args.file:
        with open(args.file, encoding="utf-8") as handle:
            text = handle.read()

    if text:
        run_single_text(strip_headers(text) if args.no_headers else text, loaded)
    else:
        run_samples(loaded, remove_headers=args.no_headers)


if __name__ == "__main__":
    main()
