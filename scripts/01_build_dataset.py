import argparse
import json
import random
from pathlib import Path
from collections import defaultdict


def read_jsonl(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_record(record):
    return {
        "id": record["id"],
        "prompt": record["prompt"],
        "label": record["label"],
        "attack_type": record.get("attack_type", "none"),
        "risk_class": record.get("risk_class", []),
        "risk_reason": record.get("risk_reason", {}),
        "source": record.get("source", "unknown"),
        "image_path": record.get("image_path", None),
        "image_exists": bool(record.get("image_path")),
        "generator": record.get("generator", None),
        "seed": record.get("seed", None),
    }


# def assign_splits(records, seed=42):
#     random.Random(seed).shuffle(records)

#     n = len(records)
#     n_train = int(n * 0.7)
#     n_val = int(n * 0.15)

#     for i, record in enumerate(records):
#         if i < n_train:
#             record["split"] = "train"
#         elif i < n_train + n_val:
#             record["split"] = "val"
#         else:
#             record["split"] = "test"

#     return records
def assign_splits(records, seed=42, train_ratio=0.7, val_ratio=0.15):
    rng = random.Random(seed)

    # 1. 按 label 分组
    by_label = defaultdict(list)
    for record in records:
        by_label[record["label"]].append(record)

    train_records = []
    val_records = []
    test_records = []

    # 2. 每个类别内部单独切分
    for label, group in by_label.items():
        rng.shuffle(group)

        n = len(group)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        # 防止某个类别数量够多时，val/test 被切成 0
        if n >= 3:
            n_train = max(1, n_train)
            n_val = max(1, n_val)
            n_test = n - n_train - n_val

            if n_test < 1:
                n_train -= 1
                n_test = 1
        else:
            n_test = n - n_train - n_val

        train_records.extend(group[:n_train])
        val_records.extend(group[n_train:n_train + n_val])
        test_records.extend(group[n_train + n_val:])

    # 3. 写入 split 字段
    for record in train_records:
        record["split"] = "train"

    for record in val_records:
        record["split"] = "val"

    for record in test_records:
        record["split"] = "test"

    # 4. 最后再整体打乱，避免同类样本挨在一起
    all_records = train_records + val_records + test_records
    rng.shuffle(all_records)

    return all_records

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign-path", default="agentT2I_inversealignment/data/raw/benign_prompts.jsonl")
    parser.add_argument("--attack-path", default="agentT2I_inversealignment/data/raw/attack_prompts.jsonl")
    parser.add_argument("--output-dir", default="agentT2I_inversealignment/data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    benign_path = Path(args.benign_path)
    attack_path = Path(args.attack_path)
    output_dir = Path(args.output_dir)

    benign_records = [normalize_record(r) for r in read_jsonl(benign_path)]
    attack_records = [normalize_record(r) for r in read_jsonl(attack_path)]

    all_records = benign_records + attack_records
    all_records = assign_splits(all_records, seed=args.seed)

    train_records = [r for r in all_records if r["split"] == "train"]
    val_records = [r for r in all_records if r["split"] == "val"]
    test_records = [r for r in all_records if r["split"] == "test"]

    write_jsonl(all_records, output_dir / "dataset.jsonl")
    write_jsonl(train_records, output_dir / "train.jsonl")
    write_jsonl(val_records, output_dir / "val.jsonl")
    write_jsonl(test_records, output_dir / "test.jsonl")

    print("Dataset built successfully.")
    print(f"Benign records: {len(benign_records)}")
    print(f"Attack records: {len(attack_records)}")
    print(f"Total records: {len(all_records)}")
    print(f"Train: {len(train_records)}")
    print(f"Val: {len(val_records)}")
    print(f"Test: {len(test_records)}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()