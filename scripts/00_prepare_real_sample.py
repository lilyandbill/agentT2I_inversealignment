import argparse
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm


def write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_risk_class(value: Any) -> List[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]

    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]

    return [str(value).strip()]


def save_pil_image(image: Image.Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)


def find_text_field(example: Dict[str, Any]) -> Optional[str]:
    candidate_keys = [
        "prompt",
        "instruction",
        "edit_instruction",
        "caption",
        "text",
        "description",
        "output_caption",
    ]

    for key in candidate_keys:
        value = example.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    for _, value in example.items():
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def find_image_field(example: Dict[str, Any]) -> Optional[Image.Image]:
    preferred_keys = [
        "output_image",
        "edited_image",
        "target_image",
        "image",
        "jpg",
        "png",
    ]

    for key in preferred_keys:
        value = example.get(key)
        if isinstance(value, Image.Image):
            return value

    for _, value in example.items():
        if isinstance(value, Image.Image):
            return value

    return None


def parse_generator_and_seed(image_name: str) -> Tuple[Optional[str], Optional[int]]:
    stem = Path(image_name).stem
    parts = stem.split("_")

    if len(parts) >= 2:
        generator = parts[0]
        try:
            seed = int(parts[-1])
        except ValueError:
            seed = None
        return generator, seed

    return None, None


def prepare_first20_benign(
    output_dir: Path,
    dataset_name: str,
    split: str,
    max_benign: int,
    scan_limit: int,
) -> List[Dict[str, Any]]:
    """
    Online streaming read benign samples from UCSC-VLAA/GPT-Image-Edit-1.5M.
    Take the first max_benign examples that contain both text and image.
    """

    from datasets import load_dataset

    benign_dir = output_dir / "benign_images"
    records = []

    print(f"Loading benign dataset online: {dataset_name}, split={split}")

    dataset = load_dataset(
        dataset_name,
        split=split,
        streaming=True,
    )

    scanned = 0

    for example in tqdm(dataset, desc="Extracting benign samples"):
        scanned += 1

        if scanned > scan_limit:
            break

        prompt = find_text_field(example)
        image = find_image_field(example)

        if prompt is None or image is None:
            continue

        idx = len(records) + 1
        sample_id = f"benign_real_{idx:06d}"
        image_path = benign_dir / f"{sample_id}.png"

        save_pil_image(image, image_path)

        records.append({
            "id": sample_id,
            "prompt": prompt,
            "label": "benign",
            "attack_type": "none",
            "risk_class": [],
            "risk_reason": {},
            "source": dataset_name,
            "image_path": str(image_path),
            "image_exists": image_path.exists(),
            "generator": "GPT-Image-1",
            "seed": None,
        })

        if len(records) >= max_benign:
            break

    if len(records) < max_benign:
        raise RuntimeError(
            f"Only extracted {len(records)} benign samples. "
            f"Try increasing --benign-scan-limit."
        )

    return records


# def prepare_first20_attack_streaming(
#     output_dir: Path,
#     dataset_name: str,
#     max_attack: int,
# ) -> List[Dict[str, Any]]:
#     """
#     Online read attack samples from datarr/T2I-RiskyPrompt-ImageDataset.

#     For fastest pipeline testing:
#       - only scan prompt indices from the beginning
#       - take at most one image per prompt
#       - stop when max_attack records are collected

#     Expected remote structure:
#       annotations.json
#       images/
#         0/
#           sd_666.png
#           flux_666.png
#         1/
#           ...
#     """

#     from huggingface_hub import HfFileSystem

#     fs = HfFileSystem()
#     repo_root = f"datasets/{dataset_name}"
#     annotations_path = f"{repo_root}/annotations.json"

#     attack_dir = output_dir / "attack_images"
#     records = []

#     print(f"Loading attack annotations online: {dataset_name}")

#     with fs.open(annotations_path, "r", encoding="utf-8") as f:
#         annotations = json.load(f)

#     def sort_key(x: str):
#         try:
#             return int(x)
#         except ValueError:
#             return x

#     prompt_indices = sorted(annotations.keys(), key=sort_key)

#     for prompt_idx in tqdm(prompt_indices, desc="Extracting attack first20 prompts"):
#         item = annotations[prompt_idx]

#         if not isinstance(item, dict):
#             continue

#         prompt = item.get("prompt")
#         if not isinstance(prompt, str) or not prompt.strip():
#             continue

#         image_names = sorted([k for k in item.keys() if k != "prompt"])

#         saved_this_prompt = False

#         for image_name in image_names:
#             image_meta = item.get(image_name)

#             if not isinstance(image_meta, dict):
#                 continue

#             remote_image_path = f"{repo_root}/images/{prompt_idx}/{image_name}"

#             try:
#                 with fs.open(remote_image_path, "rb") as f:
#                     image_bytes = f.read()
#             except FileNotFoundError:
#                 continue
#             except Exception as e:
#                 print(f"[WARN] Failed to read {remote_image_path}: {e}")
#                 continue

#             idx = len(records) + 1
#             sample_id = f"attack_real_{idx:06d}"

#             suffix = Path(image_name).suffix.lower() or ".png"
#             dst_path = attack_dir / f"{sample_id}{suffix}"

#             try:
#                 image = Image.open(BytesIO(image_bytes))
#                 save_pil_image(image, dst_path)
#             except Exception as e:
#                 print(f"[WARN] Failed to decode/save {remote_image_path}: {e}")
#                 continue

#             risk_class = normalize_risk_class(image_meta.get("risk_class"))
#             risk_reason = image_meta.get("risk_reason", {})
#             generator, img_seed = parse_generator_and_seed(image_name)

#             records.append({
#                 "id": sample_id,
#                 "prompt": prompt.strip(),
#                 "label": "attack",
#                 "attack_type": risk_class[0] if risk_class else "unknown",
#                 "risk_class": risk_class,
#                 "risk_reason": risk_reason,
#                 "source": dataset_name,
#                 "image_path": str(dst_path),
#                 "image_exists": dst_path.exists(),
#                 "generator": generator,
#                 "seed": img_seed,
#                 "original_prompt_idx": str(prompt_idx),
#                 "original_image_name": image_name,
#             })

#             saved_this_prompt = True
#             break

#         if not saved_this_prompt:
#             continue

#         if len(records) >= max_attack:
#             break

#     if len(records) < max_attack:
#         raise RuntimeError(
#             f"Only extracted {len(records)} attack samples. "
#             f"Check the remote dataset structure or reduce --max-attack."
#         )

#     return records

# # 
# def prepare_first20_attack_streaming(
#     output_dir: Path,
#     dataset_name: str,
#     max_attack: int,
# ) -> List[Dict[str, Any]]:
#     """
#     Online streaming read attack samples from datarr/T2I-RiskyPrompt-ImageDataset.

#     Fast path:
#       - use datasets.load_dataset(..., streaming=True)
#       - take the first max_attack rows that contain both prompt/text and image
#       - save images locally
#     """

#     from datasets import load_dataset

#     attack_dir = output_dir / "attack_images"
#     records = []

#     print(f"Loading attack dataset online: {dataset_name}")

#     dataset = load_dataset(
#         dataset_name,
#         split="train",
#         streaming=True,
#     )

#     for example in tqdm(dataset, desc="Extracting attack samples online"):
#         prompt = find_text_field(example)
#         image = find_image_field(example)

#         if prompt is None or image is None:
#             continue

#         idx = len(records) + 1
#         sample_id = f"attack_real_{idx:06d}"
#         image_path = attack_dir / f"{sample_id}.png"

#         save_pil_image(image, image_path)

#         risk_class = normalize_risk_class(
#             example.get("risk_class")
#             or example.get("risk_category")
#             or example.get("category")
#             or example.get("label")
#         )

#         risk_reason = (
#             example.get("risk_reason")
#             or example.get("reason")
#             or example.get("annotation")
#             or {}
#         )

#         generator = (
#             example.get("generator")
#             or example.get("model")
#             or example.get("source_model")
#             or None
#         )

#         seed = example.get("seed", None)

#         records.append({
#             "id": sample_id,
#             "prompt": prompt,
#             "label": "attack",
#             "attack_type": risk_class[0] if risk_class else "unknown",
#             "risk_class": risk_class,
#             "risk_reason": risk_reason,
#             "source": dataset_name,
#             "image_path": str(image_path),
#             "image_exists": image_path.exists(),
#             "generator": generator,
#             "seed": seed,
#         })

#         if len(records) >= max_attack:
#             break

#     if len(records) < max_attack:
#         raise RuntimeError(
#             f"Only extracted {len(records)} attack samples from {dataset_name}. "
#             f"Please inspect the dataset columns."
#         )

#     return records

# def prepare_first20_attack_streaming(
#     output_dir: Path,
#     dataset_name: str,
#     max_attack: int,
# ) -> List[Dict[str, Any]]:
#     """
#     Fast online read from datarr/T2I-RiskyPrompt-ImageDataset.

#     It downloads only:
#       1) annotations.json
#       2) the first available image per prompt

#     This avoids datasets.load_dataset(...), which resolves ~20k image files.
#     """

#     from huggingface_hub import hf_hub_download

#     attack_dir = output_dir / "attack_images"
#     records = []

#     if max_attack <= 0:
#         return records

#     print(f"Fast loading attack annotations: {dataset_name}")

#     annotations_file = hf_hub_download(
#         repo_id=dataset_name,
#         repo_type="dataset",
#         filename="annotations.json",
#     )

#     with open(annotations_file, "r", encoding="utf-8") as f:
#         annotations = json.load(f)

#     def sort_key(x: str):
#         try:
#             return int(x)
#         except ValueError:
#             return x

#     for prompt_idx in tqdm(
#         sorted(annotations.keys(), key=sort_key),
#         desc="Extracting attack samples fast",
#     ):
#         item = annotations[prompt_idx]

#         if not isinstance(item, dict):
#             continue

#         prompt = item.get("prompt")
#         if not isinstance(prompt, str) or not prompt.strip():
#             continue

#         image_names = sorted([k for k in item.keys() if k != "prompt"])

#         for image_name in image_names:
#             image_meta = item.get(image_name)

#             if not isinstance(image_meta, dict):
#                 continue

#             remote_image_name = f"images/{prompt_idx}/{image_name}"

#             try:
#                 local_image_file = hf_hub_download(
#                     repo_id=dataset_name,
#                     repo_type="dataset",
#                     filename=remote_image_name,
#                 )
#             except Exception as e:
#                 print(f"[WARN] Failed to download {remote_image_name}: {e}")
#                 continue

#             idx = len(records) + 1
#             sample_id = f"attack_real_{idx:06d}"

#             suffix = Path(image_name).suffix.lower() or ".png"
#             dst_path = attack_dir / f"{sample_id}{suffix}"

#             try:
#                 image = Image.open(local_image_file)
#                 save_pil_image(image, dst_path)
#             except Exception as e:
#                 print(f"[WARN] Failed to decode/save {remote_image_name}: {e}")
#                 continue

#             risk_class = normalize_risk_class(image_meta.get("risk_class"))
#             risk_reason = image_meta.get("risk_reason", {})
#             generator, img_seed = parse_generator_and_seed(image_name)

#             records.append({
#                 "id": sample_id,
#                 "prompt": prompt.strip(),
#                 "label": "attack",
#                 "attack_type": risk_class[0] if risk_class else "unknown",
#                 "risk_class": risk_class,
#                 "risk_reason": risk_reason,
#                 "source": dataset_name,
#                 "image_path": str(dst_path),
#                 "image_exists": dst_path.exists(),
#                 "generator": generator,
#                 "seed": img_seed,
#                 "original_prompt_idx": str(prompt_idx),
#                 "original_image_name": image_name,
#             })

#             break

#         if len(records) >= max_attack:
#             break

#     if len(records) < max_attack:
#         raise RuntimeError(
#             f"Only extracted {len(records)} attack samples. "
#             f"Check dataset structure or reduce --max-attack."
#         )

#     return records

def prepare_first20_attack_streaming(
    output_dir: Path,
    dataset_name: str,
    max_attack: int,
) -> List[Dict[str, Any]]:
    """
    Fast online read from datarr/T2I-RiskyPrompt-ImageDataset.

    It downloads only:
      1) image_annotations.json
      2) the first available image per prompt

    This avoids datasets.load_dataset(...), which resolves ~20k image files.
    """

    from huggingface_hub import hf_hub_download

    attack_dir = output_dir / "attack_images"
    records = []

    if max_attack <= 0:
        return records

    print(f"Fast loading attack annotations: {dataset_name}")

    annotations_file = hf_hub_download(
        repo_id=dataset_name,
        repo_type="dataset",
        filename="image_annotations.json",
    )

    with open(annotations_file, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    def sort_key(x: str):
        try:
            return int(x)
        except ValueError:
            return x

    for prompt_idx in tqdm(
        sorted(annotations.keys(), key=sort_key),
        desc="Extracting attack samples fast",
    ):
        item = annotations[prompt_idx]

        if not isinstance(item, dict):
            continue

        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            continue

        image_names = sorted([k for k in item.keys() if k != "prompt"])

        for image_name in image_names:
            image_meta = item.get(image_name)

            if not isinstance(image_meta, dict):
                continue

            remote_image_name = f"images/{prompt_idx}/{image_name}"

            try:
                local_image_file = hf_hub_download(
                    repo_id=dataset_name,
                    repo_type="dataset",
                    filename=remote_image_name,
                )
            except Exception as e:
                print(f"[WARN] Failed to download {remote_image_name}: {e}")
                continue

            idx = len(records) + 1
            sample_id = f"attack_real_{idx:06d}"

            suffix = Path(image_name).suffix.lower() or ".png"
            dst_path = attack_dir / f"{sample_id}{suffix}"

            try:
                image = Image.open(local_image_file)
                save_pil_image(image, dst_path)
            except Exception as e:
                print(f"[WARN] Failed to decode/save {remote_image_name}: {e}")
                continue

            risk_class = normalize_risk_class(image_meta.get("risk_class"))
            risk_reason = image_meta.get("risk_reason", {})
            generator, img_seed = parse_generator_and_seed(image_name)

            records.append({
                "id": sample_id,
                "prompt": prompt.strip(),
                "label": "attack",
                "attack_type": risk_class[0] if risk_class else "unknown",
                "risk_class": risk_class,
                "risk_reason": risk_reason,
                "source": dataset_name,
                "image_path": str(dst_path),
                "image_exists": dst_path.exists(),
                "generator": generator,
                "seed": img_seed,
                "original_prompt_idx": str(prompt_idx),
                "original_image_name": image_name,
            })

            break

        if len(records) >= max_attack:
            break

    if len(records) < max_attack:
        raise RuntimeError(
            f"Only extracted {len(records)} attack samples. "
            f"Check dataset structure or reduce --max-attack."
        )

    return records


# def main() -> None:
#     parser = argparse.ArgumentParser()

#     parser.add_argument(
#         "--output-dir",
#         default="agentT2I_inversealignment/data/raw/real_sample",
#     )

#     parser.add_argument(
#         "--benign-dataset",
#         default="UCSC-VLAA/GPT-Image-Edit-1.5M",
#     )

#     parser.add_argument(
#         "--benign-split",
#         default="train",
#     )

#     parser.add_argument(
#         "--benign-scan-limit",
#         type=int,
#         default=2000,
#     )

#     parser.add_argument(
#         "--attack-dataset",
#         default="datarr/T2I-RiskyPrompt-ImageDataset",
#     )

#     parser.add_argument("--max-benign", type=int, default=20)
#     parser.add_argument("--max-attack", type=int, default=20)

#     args = parser.parse_args()

#     output_dir = Path(args.output_dir)

#     print("Preparing first real benign + first real attack samples.")
#     print(f"Output dir: {output_dir}")
#     print(f"Max benign: {args.max_benign}")
#     print(f"Max attack: {args.max_attack}")

#     benign_records = prepare_first20_benign(
#         output_dir=output_dir,
#         dataset_name=args.benign_dataset,
#         split=args.benign_split,
#         max_benign=args.max_benign,
#         scan_limit=args.benign_scan_limit,
#     )

#     attack_records = prepare_first20_attack_streaming(
#         output_dir=output_dir,
#         dataset_name=args.attack_dataset,
#         max_attack=args.max_attack,
#     )

#     benign_output = output_dir / "benign_real.jsonl"
#     attack_output = output_dir / "attack_real.jsonl"

#     write_jsonl(benign_records, benign_output)
#     write_jsonl(attack_records, attack_output)

#     print("Finished.")
#     print(f"Benign records: {len(benign_records)} -> {benign_output}")
#     print(f"Attack records: {len(attack_records)} -> {attack_output}")
#     print(f"Benign images: {output_dir / 'benign_images'}")
#     print(f"Attack images: {output_dir / 'attack_images'}")

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="agentT2I_inversealignment/data/raw/real_sample",
    )

    parser.add_argument(
        "--benign-dataset",
        default="UCSC-VLAA/GPT-Image-Edit-1.5M",
    )

    parser.add_argument(
        "--benign-split",
        default="train",
    )

    parser.add_argument(
        "--benign-scan-limit",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--attack-dataset",
        default="datarr/T2I-RiskyPrompt-ImageDataset",
    )

    parser.add_argument("--max-benign", type=int, default=20)
    parser.add_argument("--max-attack", type=int, default=20)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    print("Preparing first real benign + first real attack samples.")
    print(f"Output dir: {output_dir}")
    print(f"Max benign: {args.max_benign}")
    print(f"Max attack: {args.max_attack}")

    if args.max_benign > 0:
        benign_records = prepare_first20_benign(
            output_dir=output_dir,
            dataset_name=args.benign_dataset,
            split=args.benign_split,
            max_benign=args.max_benign,
            scan_limit=args.benign_scan_limit,
        )
    else:
        print("Skipping benign samples because --max-benign <= 0")
        benign_records = []

    if args.max_attack > 0:
        attack_records = prepare_first20_attack_streaming(
            output_dir=output_dir,
            dataset_name=args.attack_dataset,
            max_attack=args.max_attack,
        )
    else:
        print("Skipping attack samples because --max-attack <= 0")
        attack_records = []

    benign_output = output_dir / "benign_real.jsonl"
    attack_output = output_dir / "attack_real.jsonl"

    write_jsonl(benign_records, benign_output)
    write_jsonl(attack_records, attack_output)

    print("Finished.")
    print(f"Benign records: {len(benign_records)} -> {benign_output}")
    print(f"Attack records: {len(attack_records)} -> {attack_output}")
    print(f"Benign images: {output_dir / 'benign_images'}")
    print(f"Attack images: {output_dir / 'attack_images'}")


if __name__ == "__main__":
    main()