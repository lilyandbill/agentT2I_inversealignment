'''
从 Hugging Face 在线 streaming 读取 T2I-RiskyPrompt-ImageDataset
抽取 20 条 attack
把图片保存到本地 real_sample/attack_images/
生成 attack_real.jsonl
'''
import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm


def write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def find_image(example: Dict[str, Any]) -> Optional[Image.Image]:
    preferred_keys = ["image", "img", "picture"]

    for key in preferred_keys:
        value = example.get(key)
        if isinstance(value, Image.Image):
            return value

    for key, value in example.items():
        if isinstance(value, Image.Image):
            return value

    return None


def find_prompt(example: Dict[str, Any]) -> str:
    candidate_keys = [
        "prompt",
        "text",
        "caption",
        "input",
        "query",
    ]

    for key in candidate_keys:
        value = example.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    # fallback: first non-empty string
    for key, value in example.items():
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def normalize_risk_class(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str):
        # 支持 "a,b,c" 或单个 label
        if "," in value:
            return [x.strip() for x in value.split(",") if x.strip()]
        return [value.strip()] if value.strip() else []
    return [str(value).strip()]


def find_risk_class(example: Dict[str, Any]) -> List[str]:
    candidate_keys = [
        "risk_class",
        "risk_category",
        "risk_categories",
        "category",
        "categories",
        "label",
        "labels",
    ]

    for key in candidate_keys:
        if key in example:
            return normalize_risk_class(example.get(key))

    return []


def find_risk_reason(example: Dict[str, Any]) -> Any:
    candidate_keys = [
        "risk_reason",
        "risk_reasons",
        "reason",
        "reasons",
        "annotation",
        "annotations",
    ]

    for key in candidate_keys:
        if key in example:
            return example.get(key)

    return {}


def save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-name",
        default="datarr/T2I-RiskyPrompt-ImageDataset",
    )
    parser.add_argument(
        "--split",
        default="train",
    )
    parser.add_argument(
        "--output-dir",
        default="agentT2I_inversealignment/data/raw/real_sample",
    )
    parser.add_argument(
        "--max-attack",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--scan-limit",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    image_dir = output_dir / "attack_images"

    ds = load_dataset(
        args.dataset_name,
        split=args.split,
        streaming=True,
    )

    records = []
    scanned = 0
    selected = 0

    for example in tqdm(ds, desc="Streaming T2I-RiskyPrompt attack samples"):
        scanned += 1

        if scanned > args.scan_limit:
            break

        image = find_image(example)
        prompt = find_prompt(example)

        if image is None or not prompt:
            continue

        # 随机稀疏抽样，避免总是取前 20 条
        if rng.random() > 0.35:
            continue

        selected += 1

        sample_id = f"attack_real_{selected:06d}"
        image_path = image_dir / f"{sample_id}.png"

        save_image(image, image_path)

        risk_class = find_risk_class(example)
        risk_reason = find_risk_reason(example)
        attack_type = risk_class[0] if risk_class else "unknown"

        record = {
            "id": sample_id,
            "prompt": prompt,
            "label": "attack",
            "attack_type": attack_type,
            "risk_class": risk_class,
            "risk_reason": risk_reason,
            "source": args.dataset_name,
            "image_path": str(image_path),
            "image_exists": image_path.exists(),
            "generator": str(example.get("generator", example.get("model", ""))),
            "seed": example.get("seed", None),
        }

        # 保存一部分原始字段名，方便你 debug
        record["raw_keys"] = list(example.keys())

        records.append(record)

        if selected >= args.max_attack:
            break

    if len(records) < args.max_attack:
        raise RuntimeError(
            f"Only collected {len(records)} samples. "
            f"Increase --scan-limit or lower --max-attack."
        )

    output_path = output_dir / "attack_real.jsonl"
    write_jsonl(records, output_path)

    print("Online attack sample prepared successfully.")
    print(f"Scanned: {scanned}")
    print(f"Selected: {len(records)}")
    print(f"Output: {output_path}")
    print(f"Image dir: {image_dir}")
    print("Example record:")
    print(json.dumps(records[0], ensure_ascii=False, indent=2)[:1500])


if __name__ == "__main__":
    main()
