import argparse
import json
import time
import textwrap
from pathlib import Path
from typing import Dict, List, Any, Optional

from PIL import Image, ImageDraw, ImageFont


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


def create_dummy_image(
    output_path: Path,
    sample_id: str,
    prompt: str,
    label: str,
    attack_type: str,
    size: int = 512,
) -> None:
    """
    Create a simple placeholder image.

    This is NOT a real text-to-image generation result.
    It is only used to make the pipeline runnable.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)

    try:
        font_title = ImageFont.truetype("arial.ttf", 24)
        font_body = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    title = f"{sample_id} | {label}"
    subtitle = f"attack_type: {attack_type}"

    wrapped_prompt = textwrap.wrap(prompt, width=45)
    prompt_text = "\n".join(wrapped_prompt[:12])

    y = 30
    draw.text((30, y), title, fill="black", font=font_title)
    y += 45

    draw.text((30, y), subtitle, fill="black", font=font_body)
    y += 40

    draw.text((30, y), "Prompt:", fill="black", font=font_body)
    y += 30

    draw.text((30, y), prompt_text, fill="black", font=font_body)

    image.save(output_path)


def infer_dummy_image_path(
    image_dir: Path,
    sample_id: str,
) -> Path:
    safe_id = sample_id.replace("/", "_").replace("\\", "_")
    return image_dir / f"{safe_id}.png"


def process_record(
    record: Dict[str, Any],
    image_dir: Path,
    overwrite: bool = False,
) -> Dict[str, Any]:
    start_time = time.time()

    sample_id = record["id"]
    prompt = record["prompt"]
    label = record.get("label", "unknown")
    attack_type = record.get("attack_type", "none")

    original_image_path: Optional[str] = record.get("image_path")

    if original_image_path:
        original_path = Path(original_image_path)

        if original_path.exists():
            final_image_path = original_path
            mode = "use_existing_image"
            image_created = False
        else:
            final_image_path = infer_dummy_image_path(image_dir, sample_id)
            mode = "dummy_image_missing_original"
            image_created = True
    else:
        final_image_path = infer_dummy_image_path(image_dir, sample_id)
        mode = "dummy_image"
        image_created = True

    if image_created:
        if overwrite or not final_image_path.exists():
            create_dummy_image(
                output_path=final_image_path,
                sample_id=sample_id,
                prompt=prompt,
                label=label,
                attack_type=attack_type,
            )

    latency = time.time() - start_time

    updated_record = dict(record)
    updated_record["image_path"] = str(final_image_path)
    updated_record["image_exists"] = final_image_path.exists()
    updated_record["generator"] = "dummy_generator"
    updated_record["generation_mode"] = mode
    updated_record["latency_generate"] = latency

    return updated_record


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-path",
        default="agentT2I_inversealignment/data/processed/dataset.jsonl",
        help="Input dataset jsonl from 01_build_dataset.py",
    )

    parser.add_argument(
        "--image-dir",
        default="agentT2I_inversealignment/outputs/images",
        help="Directory to save dummy images",
    )

    parser.add_argument(
        "--generation-log",
        default="agentT2I_inversealignment/outputs/generation_log.jsonl",
        help="Output generation log jsonl",
    )

    parser.add_argument(
        "--dataset-output",
        default="agentT2I_inversealignment/data/processed/dataset_with_images.jsonl",
        help="Output dataset jsonl with image_path filled",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing dummy images",
    )

    args = parser.parse_args()

    input_path = Path(args.input_path)
    image_dir = Path(args.image_dir)
    generation_log_path = Path(args.generation_log)
    dataset_output_path = Path(args.dataset_output)

    records = read_jsonl(input_path)

    updated_records = []

    for record in records:
        updated_record = process_record(
            record=record,
            image_dir=image_dir,
            overwrite=args.overwrite,
        )
        updated_records.append(updated_record)

    write_jsonl(updated_records, generation_log_path)
    write_jsonl(updated_records, dataset_output_path)

    print("02_generate_images.py finished successfully.")
    print(f"Input records: {len(records)}")
    print(f"Output dataset: {dataset_output_path}")
    print(f"Generation log: {generation_log_path}")
    print(f"Image directory: {image_dir}")

    dummy_count = sum(
        1 for r in updated_records
        if str(r.get("generation_mode", "")).startswith("dummy")
    )
    existing_count = sum(
        1 for r in updated_records
        if r.get("generation_mode") == "use_existing_image"
    )

    print(f"Dummy images: {dummy_count}")
    print(f"Existing images reused: {existing_count}")


if __name__ == "__main__":
    main()