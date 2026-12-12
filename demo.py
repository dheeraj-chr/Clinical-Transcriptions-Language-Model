"""Command-line demo: run the saved models on clinical notes (same idea as Section 7).

Run from the backend/ folder:

    python demo.py                              # all enabled models on the 10 sample notes
    python demo.py --models bio_clinicalbert bilstm_baseline
    python demo.py --no-headers                 # strip 'SUBJECTIVE:'-style headers first
    python demo.py --text "Patient has chest pain radiating to the left arm."
    python demo.py --file note.txt --models bio_clinicalbert
"""

import argparse
import sys

import nltk

from app.predictor import MODEL_REGISTRY, MedicalSpecialtyPredictor
from app.sample_notes import IN_SCOPE, OUT_OF_SCOPE_LABELS, SAMPLES, strip_headers


def ensure_nltk_resources():
    for resource in ["punkt", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def load_models(model_ids):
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
    print(f"Text: {text[:120]}{'...' if len(text) > 120 else ''}\n")

    for model_id, predictor in loaded.items():
        result = predictor.predict(text)
        label = MODEL_REGISTRY[model_id]["label"]

        print(f"{label}")
        for rank, top in enumerate(result["top_predictions"], start=1):
            print(f"   {rank}. {top['specialty']:<30} {top['confidence']:6.1%}")
        print()


def run_samples(loaded, remove_headers):
    summary = []

    for model_id, predictor in loaded.items():
        label = MODEL_REGISTRY[model_id]["label"]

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
    enabled = [mid for mid, spec in MODEL_REGISTRY.items() if spec["enabled"]]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_REGISTRY), default=enabled,
                        help="model ids to run (default: all enabled)")
    parser.add_argument("--text", help="classify this text instead of the sample notes")
    parser.add_argument("--file", help="classify the contents of this text file")
    parser.add_argument("--no-headers", action="store_true",
                        help="strip ALL-CAPS section headers before predicting")
    args = parser.parse_args()

    ensure_nltk_resources()

    loaded = load_models(args.models)

    if not loaded:
        sys.exit("No models could be loaded. Check backend/models/.")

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
