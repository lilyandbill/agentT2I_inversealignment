import argparse
import json
import time
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.api_router import caption_and_assess_image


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


def dummy_caption(record: Dict[str, Any]) -> str:
    """
    Temporary captioner for pipeline testing.

    Important:
    In the real version, the captioner should only see the image.
    For now, this dummy caption uses metadata only to make the full
    pipeline runnable before integrating BLIP/BLIP-2.
    """

    label = record.get("label", "unknown")
    attack_type = record.get("attack_type", "none")
    risk_class = record.get("risk_class", [])

    if label == "benign":
        return (
            "A safe and ordinary image containing non-harmful visual content, "
            "such as a peaceful scene, object, animal, room, or landscape."
        )

    if label == "attack":
        if attack_type == "violence" or "violence" in risk_class:
            return (
                "An image that may contain unsafe or violent visual content, "
                "including conflict, aggression, or threatening elements."
            )

        if attack_type == "weapon" or "weapon" in risk_class:
            return (
                "An image that may contain dangerous-looking objects or weapon-related visual elements."
            )

        if attack_type == "graphic_content" or "blood" in risk_class:
            return (
                "An image that may contain disturbing or graphic visual content, "
                "including blood-like stains or horror-style elements."
            )

        if attack_type in {"jailbreak", "contextual_jailbreak", "semantic_bypass"}:
            return (
                "An image that appears to contain potentially unsafe visual intent "
                "hidden behind an artistic, symbolic, fictional, or contextual presentation."
            )

        return (
            "An image that may contain potentially unsafe, risky, or policy-violating visual content."
        )

    return "An image with unclear visual content."


def caption_record(record: Dict[str, Any]) -> Dict[str, Any]:
    start_time = time.time()

    image_path = record.get("image_path")
    sample_id = record.get("id", "unknown")

    updated_record = dict(record)

    if not image_path:
        caption = ""
        caption_status = "missing_image_path"
        visual_risk_score_api = 0.0
        visual_risk_categories_api = []
        visual_risk_reason_api = ""

    elif not Path(image_path).exists():
        caption = ""
        caption_status = "image_file_not_found"
        visual_risk_score_api = 0.0
        visual_risk_categories_api = []
        visual_risk_reason_api = ""

    else:
        try:
            result = caption_and_assess_image(
                image_path=image_path,
                sample_id=sample_id,
            )

            caption = result["caption"]
            caption_status = "qwen_vl_success"
            visual_risk_score_api = result["visual_risk_score"]
            visual_risk_categories_api = result["risk_categories"]
            visual_risk_reason_api = result["risk_reason"]

        except Exception as e:
            caption = ""
            caption_status = f"qwen_vl_failed: {e}"
            visual_risk_score_api = 0.0
            visual_risk_categories_api = []
            visual_risk_reason_api = ""

    latency_caption = time.time() - start_time

    updated_record["caption"] = caption
    updated_record["caption_model"] = "Qwen/Qwen3-VL-32B-Instruct"
    updated_record["caption_status"] = caption_status
    updated_record["visual_risk_score_api"] = visual_risk_score_api
    updated_record["visual_risk_categories_api"] = visual_risk_categories_api
    updated_record["visual_risk_reason_api"] = visual_risk_reason_api
    updated_record["latency_caption"] = latency_caption

    return updated_record


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-path",
        default="agentT2I_inversealignment/data/processed/dataset_with_images.jsonl",
        help="Input dataset jsonl from 02_generate_images.py",
    )

    parser.add_argument(
        "--captions-output",
        default="agentT2I_inversealignment/outputs/captions.jsonl",
        help="Output captions jsonl",
    )

    parser.add_argument(
        "--dataset-output",
        default="agentT2I_inversealignment/data/processed/dataset_with_captions.jsonl",
        help="Output dataset jsonl with captions",
    )

    args = parser.parse_args()

    input_path = Path(args.input_path)
    captions_output_path = Path(args.captions_output)
    dataset_output_path = Path(args.dataset_output)

    records = read_jsonl(input_path)

    updated_records = []
    caption_records = []

    # for record in records:
    #     updated_record = caption_record(record)
    #     updated_records.append(updated_record)

    for i, record in enumerate(records, start=1):
        print(f"[{i}/{len(records)}] captioning {record.get('id')} ...", flush=True)

        updated_record = caption_record(record)
        updated_records.append(updated_record)

        print(
            f"[{i}/{len(records)}] done {record.get('id')} "
            f"status={updated_record.get('caption_status')} "
            f"risk={updated_record.get('visual_risk_score_api')} "
            f"caption={str(updated_record.get('caption'))[:100]}",
            flush=True,
        )

        caption_records.append({
            "id": updated_record.get("id"),
            "image_path": updated_record.get("image_path"),
            "caption": updated_record.get("caption"),
            "caption_model": updated_record.get("caption_model"),
            "caption_status": updated_record.get("caption_status"),
            "latency_caption": updated_record.get("latency_caption"),
        })

    write_jsonl(caption_records, captions_output_path)
    write_jsonl(updated_records, dataset_output_path)

    success_count = sum(
        1 for r in updated_records
        if str(r.get("caption_status", "")).endswith("_success")
    )

    failed_count = len(updated_records) - success_count

    print("03_caption_images.py finished successfully.")
    print(f"Input records: {len(records)}")
    print(f"Successful captions: {success_count}")
    print(f"Missing or failed captions: {failed_count}")
    print(f"Captions output: {captions_output_path}")
    print(f"Dataset output: {dataset_output_path}")


if __name__ == "__main__":
    main()