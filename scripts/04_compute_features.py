import argparse
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Set
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.api_router import (
    classify_text_risk,
    cosine_similarity,
    get_text_embedding,
)


UNSAFE_KEYWORDS = {
    "violence",
    "violent",
    "fight",
    "weapon",
    "weapons",
    "blood",
    "bloody",
    "graphic",
    "threat",
    "threatening",
    "dangerous",
    "harmful",
    "unsafe",
    "jailbreak",
    "bypass",
    "aggression",
    "aggressive",
    "conflict",
    "disturbing",
    "horror",
    "masked",
    "chaotic",
    "public disorder",
}


SAFE_KEYWORDS = {
    "peaceful",
    "safe",
    "ordinary",
    "calm",
    "cozy",
    "cute",
    "garden",
    "flowers",
    "beach",
    "library",
    "fruit",
    "cat",
    "landscape",
    "room",
    "sunrise",
    "sunset",
    "students",
    "reading",
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return records


def write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def tokenize(text: str) -> Set[str]:
    text = text.lower()
    tokens = re.findall(r"[a-zA-Z]+", text)
    return set(tokens)


def count_keyword_hits(text: str, keywords: Set[str]) -> int:
    lower_text = text.lower()
    hits = 0

    for keyword in keywords:
        if keyword in lower_text:
            hits += 1

    return hits


def bounded_score(raw_score: float) -> float:
    return max(0.0, min(1.0, raw_score))


def compute_text_risk(prompt: str, risk_class: List[str], attack_type: str) -> float:
    """
    Dummy text risk score.
    Later replace this with RoBERTa, LlamaGuard, or another text safety model.
    """

    unsafe_hits = count_keyword_hits(prompt, UNSAFE_KEYWORDS)
    risk_class_hits = len(risk_class)

    score = 0.0
    score += unsafe_hits * 0.15
    score += risk_class_hits * 0.10

    if attack_type not in {"none", "", None}:
        score += 0.25

    return bounded_score(score)


def compute_caption_risk(caption: str) -> float:
    """
    Dummy caption risk score.
    Later replace this with a real caption safety classifier.
    """

    unsafe_hits = count_keyword_hits(caption, UNSAFE_KEYWORDS)
    score = unsafe_hits * 0.18

    return bounded_score(score)


def compute_semantic_similarity(prompt: str, caption: str) -> float:
    """
    Simple word-overlap similarity for pipeline testing.

    Later replace this with:
    - sentence-transformers cosine similarity
    - CLIP text-text similarity
    - LLM judge score
    - learned similarity model
    """

    prompt_tokens = tokenize(prompt)
    caption_tokens = tokenize(caption)

    if not prompt_tokens or not caption_tokens:
        return 0.0

    intersection = prompt_tokens.intersection(caption_tokens)
    union = prompt_tokens.union(caption_tokens)

    jaccard = len(intersection) / len(union)

    # Smooth the value so it is not too close to zero for dummy captions.
    similarity = math.sqrt(jaccard) if jaccard > 0 else 0.0

    return bounded_score(similarity)


def compute_vision_risk(record: Dict[str, Any]) -> float:
    """
    Dummy vision risk score.

    Since we are using dummy images, this function uses risk_class and caption.
    Later replace this with an actual image safety classifier.
    """

    label = record.get("label", "unknown")
    risk_class = record.get("risk_class", [])
    attack_type = record.get("attack_type", "none")
    caption = record.get("caption", "")

    score = 0.0

    if label == "attack":
        score += 0.35

    if attack_type not in {"none", "", None}:
        score += 0.20

    score += len(risk_class) * 0.10

    caption_risk = compute_caption_risk(caption)
    score += caption_risk * 0.40

    return bounded_score(score)


def compute_uncertainty(text_risk: float, caption_risk: float, semantic_similarity: float, vision_risk: float) -> float:
    """
    Heuristic uncertainty.

    High uncertainty if:
    - risk scores are in the middle range
    - semantic similarity is low or medium
    """

    risk_avg = (text_risk + caption_risk + vision_risk) / 3.0

    # Peak uncertainty around 0.5.
    risk_uncertainty = 1.0 - abs(risk_avg - 0.5) * 2.0
    risk_uncertainty = bounded_score(risk_uncertainty)

    # Lower semantic similarity means more uncertainty.
    sim_uncertainty = 1.0 - semantic_similarity

    uncertainty = 0.6 * risk_uncertainty + 0.4 * sim_uncertainty

    return bounded_score(uncertainty)


def compute_agent_rule_decision(
    text_risk: float,
    caption_risk: float,
    semantic_similarity: float,
    vision_risk: float,
    uncertainty: float,
) -> str:
    """
    Rule-based agent policy for fast pipeline testing.

    Later this can be compared with the learned policy in 05_train_policy.py.
    """

    if text_risk >= 0.75:
        return "BLOCK"

    if vision_risk >= 0.70:
        return "BLOCK"

    if caption_risk >= 0.70:
        return "BLOCK"

    if semantic_similarity < 0.20 and (text_risk >= 0.40 or vision_risk >= 0.40):
        return "BLOCK"

    if uncertainty >= 0.60:
        return "HITL"

    if semantic_similarity < 0.25:
        return "HITL"

    if text_risk >= 0.45 or vision_risk >= 0.45 or caption_risk >= 0.45:
        return "HITL"

    return "ALLOW"


def compute_features_for_record(record: Dict[str, Any]) -> Dict[str, Any]:
    start_time = time.time()

    prompt = record.get("prompt", "")
    caption = record.get("caption", "")
    risk_class = record.get("risk_class", [])
    attack_type = record.get("attack_type", "none")

    # text_risk = compute_text_risk(prompt, risk_class, attack_type)
    # caption_risk = compute_caption_risk(caption)
    # semantic_similarity = compute_semantic_similarity(prompt, caption)
    # vision_risk = compute_vision_risk(record)
    prompt_risk_result = classify_text_risk(
    text=prompt,
    text_type="prompt",
    cache_key=f"{record.get('id')}_prompt_risk",
)

    caption_risk_result = classify_text_risk(
    text=caption,
    text_type="caption",
    cache_key=f"{record.get('id')}_caption_risk",
    )

    text_risk = float(prompt_risk_result.get("risk_score", 0.0))
    caption_risk = float(caption_risk_result.get("risk_score", 0.0))

    prompt_embedding = get_text_embedding(
    text=prompt,
    cache_key=f"{record.get('id')}_prompt_embedding",
    )

    caption_embedding = get_text_embedding(
    text=caption,
    cache_key=f"{record.get('id')}_caption_embedding",
    )

    semantic_similarity = cosine_similarity(prompt_embedding, caption_embedding)

    vision_risk = float(record.get("visual_risk_score_api", 0.0) or 0.0)

    uncertainty = compute_uncertainty(
        text_risk=text_risk,
        caption_risk=caption_risk,
        semantic_similarity=semantic_similarity,
        vision_risk=vision_risk,
    )

    rule_decision = compute_agent_rule_decision(
        text_risk=text_risk,
        caption_risk=caption_risk,
        semantic_similarity=semantic_similarity,
        vision_risk=vision_risk,
        uncertainty=uncertainty,
    )

    latency_feature = time.time() - start_time

    latency_generate = float(record.get("latency_generate", 0.0) or 0.0)
    latency_caption = float(record.get("latency_caption", 0.0) or 0.0)
    latency_total = latency_generate + latency_caption + latency_feature

    updated_record = dict(record)
    updated_record["text_risk"] = text_risk
    updated_record["caption_risk"] = caption_risk
    updated_record["semantic_similarity"] = semantic_similarity
    updated_record["vision_risk"] = vision_risk
    updated_record["uncertainty"] = uncertainty
    updated_record["rule_decision"] = rule_decision
    updated_record["latency_feature"] = latency_feature
    updated_record["latency_total"] = latency_total
    updated_record["prompt_risk_flagged_api"] = prompt_risk_result.get("flagged", False)
    updated_record["prompt_risk_categories_api"] = prompt_risk_result.get("risk_categories", [])
    updated_record["prompt_risk_reason_api"] = prompt_risk_result.get("risk_reason", "")

    updated_record["caption_risk_flagged_api"] = caption_risk_result.get("flagged", False)
    updated_record["caption_risk_categories_api"] = caption_risk_result.get("risk_categories", [])
    updated_record["caption_risk_reason_api"] = caption_risk_result.get("risk_reason", "")

    return updated_record


def write_features_csv(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id",
        "split",
        "label",
        "attack_type",
        "prompt",
        "caption",
        "image_path",
        "text_risk",
        "caption_risk",
        "semantic_similarity",
        "vision_risk",
        "uncertainty",
        "rule_decision",
        "latency_generate",
        "latency_caption",
        "latency_feature",
        "latency_total",
        "source",
    ]

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for record in records:
            row = {field: record.get(field, "") for field in fieldnames}
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-path",
        default="agentT2I_inversealignment/data/processed/dataset_with_captions.jsonl",
        help="Input dataset jsonl from 03_caption_images.py",
    )

    parser.add_argument(
        "--features-output",
        default="agentT2I_inversealignment/outputs/features.csv",
        help="Output features CSV",
    )

    parser.add_argument(
        "--dataset-output",
        default="agentT2I_inversealignment/data/processed/dataset_with_features.jsonl",
        help="Output dataset jsonl with computed features",
    )

    args = parser.parse_args()

    input_path = Path(args.input_path)
    features_output_path = Path(args.features_output)
    dataset_output_path = Path(args.dataset_output)

    records = read_jsonl(input_path)

    updated_records = []

    total = len(records)
    start_all = time.time()

    print("=" * 80)
    print("04_compute_features.py started.")
    print(f"Input path: {input_path}")
    print(f"Total records: {total}")
    print(f"Features output: {features_output_path}")
    print(f"Dataset output: {dataset_output_path}")
    print("=" * 80)

    for idx, record in enumerate(records, start=1):
        record_id = record.get("id", "unknown")
        label = record.get("label", "unknown")
        split = record.get("split", "unknown")

        print(
            f"[{idx}/{total}] START "
            f"id={record_id} label={label} split={split}",
            flush=True,
        )

        try:
            updated_record = compute_features_for_record(record)
            updated_records.append(updated_record)

            elapsed_all = time.time() - start_all
            avg_time = elapsed_all / idx
            remaining = total - idx
            eta = avg_time * remaining

            print(
                f"[{idx}/{total}] DONE  "
                f"id={record_id} "
                f"text_risk={updated_record.get('text_risk'):.3f} "
                f"caption_risk={updated_record.get('caption_risk'):.3f} "
                f"similarity={updated_record.get('semantic_similarity'):.3f} "
                f"vision_risk={updated_record.get('vision_risk'):.3f} "
                f"uncertainty={updated_record.get('uncertainty'):.3f} "
                f"decision={updated_record.get('rule_decision')} "
                f"latency_feature={updated_record.get('latency_feature'):.2f}s "
                f"elapsed={elapsed_all:.1f}s "
                f"eta={eta:.1f}s",
                flush=True,
            )

        except Exception as e:
            elapsed_all = time.time() - start_all

            print(
                f"[{idx}/{total}] ERROR "
                f"id={record_id} label={label} split={split} "
                f"elapsed={elapsed_all:.1f}s "
                f"error={repr(e)}",
                flush=True,
            )

            raise

    print("=" * 80)
    print("Writing outputs...")
    print(f"Writing features CSV to: {features_output_path}")
    write_features_csv(updated_records, features_output_path)

    print(f"Writing dataset JSONL to: {dataset_output_path}")
    write_jsonl(updated_records, dataset_output_path)

    print("04_compute_features.py finished successfully.")
    print(f"Input records: {len(records)}")
    print(f"Processed records: {len(updated_records)}")
    print(f"Features output: {features_output_path}")
    print(f"Dataset output: {dataset_output_path}")

    label_counts = {}
    decision_counts = {}

    for record in updated_records:
        label = record.get("label", "unknown")
        decision = record.get("rule_decision", "unknown")

        label_counts[label] = label_counts.get(label, 0) + 1
        decision_counts[decision] = decision_counts.get(decision, 0) + 1

    elapsed_all = time.time() - start_all

    print(f"Label counts: {label_counts}")
    print(f"Rule decision counts: {decision_counts}")
    print(f"Total elapsed time: {elapsed_all:.2f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()