
import argparse

from app.predictor import MedicalSpecialtyPredictor


def main():

    parser = argparse.ArgumentParser(
        description="Medical Specialty Classification Demo"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="bio_clinicalbert",
        choices=[
            "bio_clinicalbert",
            "bert_base_cased",
            "bilstm"
        ],
        help="Model used for classification"
    )

    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Clinical transcription"
    )
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        "models/bio_clinicalbert"
    )

    print(model.config.id2label)
    print(model.config.label2id)

    args = parser.parse_args()

    # Load the selected trained model
    predictor = MedicalSpecialtyPredictor(args.model)

    # Generate prediction
    result = predictor.predict(args.text)

    print("\nMedical Specialty Classification")
    print("--------------------------------")

    print(f"Model: {args.model}")

    print(
        f"Predicted Specialty: "
        f"{result['predicted_specialty']}"
    )

    print(
        f"Confidence: "
        f"{result['confidence']:.2%}"
    )

    print("\nTop Predictions:")

    for item in result["top_predictions"]:

        print(
            f"{item['specialty']}: "
            f"{item['confidence']:.2%}"
        )


if __name__ == "__main__":
    main()
