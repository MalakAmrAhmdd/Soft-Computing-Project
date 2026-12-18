import argparse
import csv
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "build"))

import soft_project as sp

from src.Fuzzy import get_satisfaction

FEATURE_CATEGORIES = {
    "sex": ("Female", "Male"),
    "day": ("Thur", "Fri", "Sat", "Sun"),
    "time": ("Lunch", "Dinner"),
}
SATISFACTION_LABELS = ("Poor", "Average", "Satisfied")
REQUIRED_COLUMNS = {"total_bill", "tip", "size", *FEATURE_CATEGORIES}
FEATURE_COUNT = 2 + sum(len(values) for values in FEATURE_CATEGORIES.values())


def ensure_tips_csv(path: Path) -> None:
    if path.exists():
        return

    import seaborn as sns

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{path} not found; downloading the seaborn tips dataset.")
    sns.load_dataset("tips").to_csv(path, index=False)


def encode_row(row: dict[str, str], row_number: int) -> tuple[list[float], float, float, int]:
    try:
        total_bill = float(row["total_bill"])
        tip = float(row["tip"])
        size = int(row["size"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric data on CSV row {row_number}") from error

    if not all(math.isfinite(value) for value in (total_bill, tip, size)):
        raise ValueError(f"Non-finite numeric data on CSV row {row_number}")
    if total_bill <= 0.0 or tip < 0.0 or size < 1:
        raise ValueError(f"Out-of-range bill, tip, or size on CSV row {row_number}")

    features = [total_bill, float(size)]
    for column, categories in FEATURE_CATEGORIES.items():
        category = row.get(column)
        if category not in categories:
            raise ValueError(
                f"Unknown {column} value {category!r} on CSV row {row_number}"
            )
        features.extend(float(category == value) for value in categories)

    return features, tip, total_bill, size


def load_samples(path: Path) -> list[tuple[list[float], float, float, int]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = set(reader.fieldnames or ())
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")

        samples = [encode_row(row, index) for index, row in enumerate(reader, start=2)]

    if len(samples) < 2:
        raise ValueError("The tips dataset must contain at least two rows")
    return samples


def classification_metrics(
    actual_labels: list[str], predicted_labels: list[str]
) -> tuple[
    list[list[int]],
    dict[str, dict[str, float]],
    dict[str, float],
    dict[str, float],
]:
    if not actual_labels or len(actual_labels) != len(predicted_labels):
        raise ValueError("Actual and predicted labels must have the same non-zero length")

    label_indexes = {label: index for index, label in enumerate(SATISFACTION_LABELS)}
    matrix = [[0 for _ in SATISFACTION_LABELS] for _ in SATISFACTION_LABELS]
    for actual, predicted in zip(actual_labels, predicted_labels):
        if actual not in label_indexes or predicted not in label_indexes:
            raise ValueError(f"Unknown satisfaction label: {actual!r} or {predicted!r}")
        matrix[label_indexes[actual]][label_indexes[predicted]] += 1

    per_class: dict[str, dict[str, float]] = {}
    for index, label in enumerate(SATISFACTION_LABELS):
        true_positive = matrix[index][index]
        false_positive = sum(
            matrix[row][index] for row in range(len(matrix)) if row != index
        )
        false_negative = sum(
            matrix[index][column]
            for column in range(len(matrix))
            if column != index
        )
        support = sum(matrix[index])
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(support),
        }

    macro = {
        metric: sum(scores[metric] for scores in per_class.values()) / len(per_class)
        for metric in ("precision", "recall", "f1")
    }
    weighted = {
        metric: sum(
            scores[metric] * scores["support"] for scores in per_class.values()
        ) / len(actual_labels)
        for metric in ("precision", "recall", "f1")
    }
    return matrix, per_class, macro, weighted


def evaluate_satisfaction(network, scaler, samples):
    predictions = []
    actual_labels = []
    predicted_labels = []
    actual_tips = []
    predicted_tips = []
    for features, actual_tip, total_bill, size in samples:
        predicted_tip = float(network.predict(scaler.transform(features))[0])
        actual_tips.append(actual_tip)
        predicted_tips.append(predicted_tip)
        _, _, actual_label = get_satisfaction(actual_tip, total_bill, size)
        ratio, score, predicted_label = get_satisfaction(
            predicted_tip, total_bill, size
        )
        actual_labels.append(actual_label)
        predicted_labels.append(predicted_label)
        predictions.append(
            (actual_tip, predicted_tip, size, ratio, score, predicted_label)
        )
    return (
        predictions,
        actual_labels,
        predicted_labels,
        regression_metrics(actual_tips, predicted_tips),
    )


def regression_metrics(actual: list[float], predicted: list[float]) -> dict[str, float]:
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have the same non-zero length")

    errors = [prediction - target for target, prediction in zip(actual, predicted)]
    mae = sum(abs(error) for error in errors) / len(errors)
    mse = sum(error * error for error in errors) / len(errors)
    mean_actual = sum(actual) / len(actual)
    total_sum_squares = sum((target - mean_actual) ** 2 for target in actual)
    residual_sum_squares = sum(error * error for error in errors)
    r_squared = (
        1.0 - residual_sum_squares / total_sum_squares
        if total_sum_squares
        else (1.0 if residual_sum_squares == 0.0 else 0.0)
    )
    return {"mae": mae, "mse": mse, "rmse": math.sqrt(mse), "r2": r_squared}


def print_classification_report(title, actual_labels, predicted_labels) -> None:
    matrix, per_class, macro, weighted = classification_metrics(
        actual_labels, predicted_labels
    )
    print(title)
    print("Confusion matrix (rows: actual, columns: predicted):")
    print(f"{'':>12}" + "".join(f"{label:>12}" for label in SATISFACTION_LABELS))
    for label, row in zip(SATISFACTION_LABELS, matrix):
        print(f"{label:>12}" + "".join(f"{value:>12}" for value in row))
    print("Class metrics:")
    print(f"{'Class':>12}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>12}")
    for label, scores in per_class.items():
        print(
            f"{label:>12}{scores['precision']:>12.3f}{scores['recall']:>12.3f}"
            f"{scores['f1']:>12.3f}{int(scores['support']):>12}"
        )
    print(
        f"{'Macro avg':>12}{macro['precision']:>12.3f}{macro['recall']:>12.3f}"
        f"{macro['f1']:>12.3f}"
    )
    print(
        f"{'Weighted avg':>12}{weighted['precision']:>12.3f}"
        f"{weighted['recall']:>12.3f}{weighted['f1']:>12.3f}"
    )


def train(args: argparse.Namespace) -> None:
    ensure_tips_csv(args.csv)
    samples = load_samples(args.csv)
    random.Random(args.seed).shuffle(samples)

    split_at = int(len(samples) * 0.8)
    train_samples = samples[:split_at]
    test_samples = samples[split_at:]
    if not train_samples or not test_samples:
        raise ValueError("The dataset is too small for an 80/20 train/test split")

    train_data = sp.Dataset(
        [sample[0] for sample in train_samples],
        [[sample[1]] for sample in train_samples],
    )

    scaler = sp.Scaler()
    scaler.fit(train_data)
    scaled_train = scaler.transform_dataset(train_data)

    config = sp.NetworkConfig([FEATURE_COUNT, 8, 1], ["tanh", "relu"])
    network = sp.Network(config, args.seed)
    hyperparameters = sp.Hyperparameters()
    hyperparameters.learning_rate = args.learning_rate
    hyperparameters.epochs = args.epochs
    hyperparameters.batch_size = args.batch_size
    hyperparameters.seed = args.seed

    loss = sp.MSELoss()
    history = sp.Trainer(network, loss, hyperparameters).train(scaled_train)
    _, train_actual, train_predicted, train_metrics = evaluate_satisfaction(
        network, scaler, train_samples
    )
    test_predictions, test_actual, test_predicted, test_metrics = evaluate_satisfaction(
        network, scaler, test_samples
    )

    sp.ModelIO.save(network, scaler, str(args.model))

    print(f"Rows: {len(samples)} (train {len(train_samples)}, test {len(test_samples)})")
    print(f"Final training loss: {history.final_loss():.4f}")
    print("Neural-network regression report (tip amount in dollars):")
    print(f"{'Split':>10}{'MAE ($)':>10}{'MSE ($^2)':>10}{'RMSE ($)':>10}{'R^2':>10}")
    for split, metrics in (
        ("Training", train_metrics),
        ("Test", test_metrics),
    ):
        print(
            f"{split:>10}{metrics['mae']:>10.2f}{metrics['mse']:>10.2f}"
            f"{metrics['rmse']:>10.2f}{metrics['r2']:>10.3f}"
        )
    print(f"Model saved to {args.model}")
    print(
        "Satisfaction labels come from the fuzzy rules applied to actual and "
        "predicted tip amounts."
    )
    print_classification_report(
        "Training satisfaction classification report:",
        train_actual,
        train_predicted,
    )
    print_classification_report(
        "Test satisfaction classification report:",
        test_actual,
        test_predicted,
    )
    print("Sample test predictions (actual tip, predicted tip, party size, satisfaction):")
    for actual_tip, predicted_tip, people, ratio, score, label in test_predictions[:5]:
        print(
            f"  actual ${actual_tip:.2f}, predicted ${predicted_tip:.2f}, "
            f"party size {people}, tip ratio {ratio:.1f}%, "
            f"satisfaction {score:.1f}/100 ({label})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the C++ neural network to predict tips and score them with fuzzy logic."
    )
    parser.add_argument("--csv", type=Path, default=ROOT / "tips.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "tips_model.nn")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
