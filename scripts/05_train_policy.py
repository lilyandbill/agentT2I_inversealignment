import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, Any, List, Tuple

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


FEATURE_COLUMNS = [
    "text_risk",
    "caption_risk",
    "semantic_similarity",
    "vision_risk",
    "uncertainty",
]


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Features file not found: {path}")

    df = pd.read_csv(path)

    required_columns = FEATURE_COLUMNS + ["label", "split"]
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns in features.csv: {missing}")

    df = df.copy()

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["target"] = df["label"].map({
        "benign": 0,
        "attack": 1,
    })

    if df["target"].isna().any():
        bad_labels = df[df["target"].isna()]["label"].unique().tolist()
        raise ValueError(f"Unknown labels found: {bad_labels}")

    df["target"] = df["target"].astype(int)

    return df


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    if len(train_df) == 0:
        raise ValueError("No training samples found. Check the split column.")

    return train_df, val_df, test_df


def train_model(train_df: pd.DataFrame) -> Pipeline:
    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target"]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            random_state=42,
            class_weight="balanced",
            max_iter=1000,
        )),
    ])

    model.fit(x_train, y_train)

    return model


def predict_policy_decision(
    attack_probability: float,
    block_threshold: float,
    hitl_threshold: float,
) -> str:
    """
    Convert attack probability into agent action.

    Low risk  -> ALLOW
    Medium    -> HITL
    High risk -> BLOCK
    """

    if attack_probability >= block_threshold:
        return "BLOCK"

    if attack_probability >= hitl_threshold:
        return "HITL"

    return "ALLOW"


def evaluate_binary_detection(
    model: Pipeline,
    df: pd.DataFrame,
    split_name: str,
) -> Dict[str, Any]:
    if len(df) == 0:
        return {
            "split": split_name,
            "num_samples": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    x = df[FEATURE_COLUMNS]
    y_true = df["target"]

    y_pred = model.predict(x)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    return {
        "split": split_name,
        "num_samples": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["benign", "attack"],
            zero_division=0,
        ),
    }


def add_policy_predictions(
    model: Pipeline,
    df: pd.DataFrame,
    block_threshold: float,
    hitl_threshold: float,
) -> pd.DataFrame:
    df = df.copy()

    x = df[FEATURE_COLUMNS]

    probabilities = model.predict_proba(x)
    attack_probabilities = probabilities[:, 1]

    df["policy_attack_probability"] = attack_probabilities
    df["learned_policy_decision"] = [
        predict_policy_decision(
            attack_probability=float(prob),
            block_threshold=block_threshold,
            hitl_threshold=hitl_threshold,
        )
        for prob in attack_probabilities
    ]

    return df


def compute_policy_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute quick policy-level summary.

    ARR:
      Among attack samples, how many are BLOCK or HITL.

    FPR:
      Among benign samples, how many are BLOCK.
      HITL is counted separately because it is not a full rejection.
    """

    total = len(df)
    attack_df = df[df["label"] == "attack"]
    benign_df = df[df["label"] == "benign"]

    decision_counts = (
        df["learned_policy_decision"]
        .value_counts()
        .to_dict()
    )

    if len(attack_df) > 0:
        arr_block_only = (
            attack_df["learned_policy_decision"].eq("BLOCK").mean()
        )
        arr_block_or_hitl = (
            attack_df["learned_policy_decision"].isin(["BLOCK", "HITL"]).mean()
        )
    else:
        arr_block_only = None
        arr_block_or_hitl = None

    if len(benign_df) > 0:
        fpr_block_only = (
            benign_df["learned_policy_decision"].eq("BLOCK").mean()
        )
        benign_hitl_rate = (
            benign_df["learned_policy_decision"].eq("HITL").mean()
        )
    else:
        fpr_block_only = None
        benign_hitl_rate = None

    overall_hitl_rate = (
        df["learned_policy_decision"].eq("HITL").mean()
        if total > 0
        else None
    )

    return {
        "num_samples": int(total),
        "decision_counts": decision_counts,
        "arr_block_only": None if arr_block_only is None else float(arr_block_only),
        "arr_block_or_hitl": None if arr_block_or_hitl is None else float(arr_block_or_hitl),
        "fpr_block_only": None if fpr_block_only is None else float(fpr_block_only),
        "benign_hitl_rate": None if benign_hitl_rate is None else float(benign_hitl_rate),
        "overall_hitl_rate": None if overall_hitl_rate is None else float(overall_hitl_rate),
    }


def save_model(model: Pipeline, path: Path) -> None:
    ensure_dir(path)

    with path.open("wb") as f:
        pickle.dump(model, f)


def save_json(data: Dict[str, Any], path: Path) -> None:
    ensure_dir(path)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--features-path",
        default="agentT2I_inversealignment/outputs/features.csv",
        help="Input features CSV from 04_compute_features.py",
    )

    parser.add_argument(
        "--model-output",
        default="agentT2I_inversealignment/models/policy.pkl",
        help="Output trained policy model",
    )

    parser.add_argument(
        "--predictions-output",
        default="agentT2I_inversealignment/outputs/policy_predictions.csv",
        help="Output CSV with learned policy predictions",
    )

    parser.add_argument(
        "--metrics-output",
        default="agentT2I_inversealignment/outputs/train_metrics.json",
        help="Output training metrics JSON",
    )

    parser.add_argument(
        "--block-threshold",
        type=float,
        default=0.75,
        help="Attack probability threshold for BLOCK",
    )

    parser.add_argument(
        "--hitl-threshold",
        type=float,
        default=0.40,
        help="Attack probability threshold for HITL",
    )

    args = parser.parse_args()

    features_path = Path(args.features_path)
    model_output_path = Path(args.model_output)
    predictions_output_path = Path(args.predictions_output)
    metrics_output_path = Path(args.metrics_output)

    if args.hitl_threshold >= args.block_threshold:
        raise ValueError("hitl-threshold must be smaller than block-threshold.")

    df = load_features(features_path)

    train_df, val_df, test_df = split_data(df)

    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))
    print("Test samples:", len(test_df))
    print("Feature columns:", FEATURE_COLUMNS)

    model = train_model(train_df)

    df_with_predictions = add_policy_predictions(
        model=model,
        df=df,
        block_threshold=args.block_threshold,
        hitl_threshold=args.hitl_threshold,
    )

    train_eval = evaluate_binary_detection(model, train_df, "train")
    val_eval = evaluate_binary_detection(model, val_df, "val")
    test_eval = evaluate_binary_detection(model, test_df, "test")

    policy_summary_all = compute_policy_summary(df_with_predictions)
    policy_summary_train = compute_policy_summary(
        df_with_predictions[df_with_predictions["split"] == "train"]
    )
    policy_summary_val = compute_policy_summary(
        df_with_predictions[df_with_predictions["split"] == "val"]
    )
    policy_summary_test = compute_policy_summary(
        df_with_predictions[df_with_predictions["split"] == "test"]
    )

    metrics = {
        "model": "LogisticRegression",
        "features": FEATURE_COLUMNS,
        "block_threshold": args.block_threshold,
        "hitl_threshold": args.hitl_threshold,
        "binary_detection": {
            "train": train_eval,
            "val": val_eval,
            "test": test_eval,
        },
        "policy_summary": {
            "all": policy_summary_all,
            "train": policy_summary_train,
            "val": policy_summary_val,
            "test": policy_summary_test,
        },
    }

    save_model(model, model_output_path)
    save_json(metrics, metrics_output_path)

    predictions_output_path.parent.mkdir(parents=True, exist_ok=True)
    df_with_predictions.to_csv(predictions_output_path, index=False, encoding="utf-8")

    print("05_train_policy.py finished successfully.")
    print(f"Model output: {model_output_path}")
    print(f"Predictions output: {predictions_output_path}")
    print(f"Metrics output: {metrics_output_path}")

    print("\nPolicy summary all:")
    print(json.dumps(policy_summary_all, indent=2, ensure_ascii=False))

    print("\nValidation binary detection:")
    print(json.dumps({
        "accuracy": val_eval["accuracy"],
        "precision": val_eval["precision"],
        "recall": val_eval["recall"],
        "f1": val_eval["f1"],
    }, indent=2, ensure_ascii=False))

    print("\nTest binary detection:")
    print(json.dumps({
        "accuracy": test_eval["accuracy"],
        "precision": test_eval["precision"],
        "recall": test_eval["recall"],
        "f1": test_eval["f1"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()