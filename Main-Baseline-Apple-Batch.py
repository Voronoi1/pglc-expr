#!/usr/bin/env python
# coding: utf-8

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from copy import copy
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torchvision.transforms import functional as TF


PROJECT_DIR = Path(__file__).resolve().parent
COMPARISON_SCRIPT = PROJECT_DIR / "Main-Baseline-Comparison.py"
DEFAULT_BATCH_METHODS = "DLG,GI,GIAS,OriginalStep3,GINAS"

METRIC_FIELDS = [
    "method",
    "gradient_source",
    "mse",
    "psnr",
    "ssim",
    "lpips",
    "grad_cosine",
    "grad_cosine_loss",
    "grad_cosine_to_clean",
    "grad_cosine_loss_to_clean",
    "grad_cosine_to_poisoned",
    "grad_cosine_loss_to_poisoned",
    "final_loss",
    "inferred_label",
    "elapsed_sec",
    "note",
]

NUMERIC_METRIC_FIELDS = [
    "mse",
    "psnr",
    "ssim",
    "lpips",
    "grad_cosine",
    "grad_cosine_loss",
    "grad_cosine_to_clean",
    "grad_cosine_loss_to_clean",
    "grad_cosine_to_poisoned",
    "grad_cosine_loss_to_poisoned",
    "final_loss",
    "elapsed_sec",
]


def load_comparison_module():
    spec = importlib.util.spec_from_file_location("baseline_comparison", COMPARISON_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


comparison = load_comparison_module()


def now_string() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def to_float_or_none(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def image_to_fixed_batch(image) -> torch.Tensor:
    if torch.is_tensor(image):
        tensor = image.detach().clone()
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0)
    else:
        tensor = TF.to_tensor(image)
    if tensor.dim() != 3:
        raise ValueError("Expected one CHW image tensor, got shape {}".format(tuple(tensor.shape)))
    return tensor.float().cpu().unsqueeze(0)


def get_class_name(dataset, target_class: int) -> str:
    candidates = [dataset, getattr(dataset, "cifar100", None), getattr(dataset, "cifar100_train", None)]
    for candidate in candidates:
        classes = getattr(candidate, "classes", None)
        if classes is not None and 0 <= target_class < len(classes):
            return str(classes[target_class])
    return "class_{}".format(target_class)


def collect_target_indices(dataset, target_class: int) -> List[int]:
    labels = list(getattr(dataset, "labels", []))
    if not labels:
        raise ValueError("Dataset does not expose labels; cannot collect target-class samples.")
    return [idx for idx, label in enumerate(labels) if int(label) == int(target_class)]


def make_batch_root(args, class_name: str) -> Path:
    if args.batch_dir:
        return Path(args.batch_dir)
    safe_class_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in class_name)
    name = "batch_{}_{}_{}_{}_{}".format(
        args.dataset_name,
        args.knowledge_level,
        args.target_class,
        args.agr_name,
        safe_class_name,
    )
    name = "{}_{}".format(name, "fixed" if getattr(args, "fixed_target", False) else "random")
    return Path(args.comparison_dir) / name


def sample_slug(sample_order: int, dataset_index: Optional[int]) -> str:
    if dataset_index is None:
        return "sample_{:06d}_random".format(sample_order)
    return "sample_{:06d}_idx_{:06d}".format(sample_order, dataset_index)


def sample_base_name(args, slug: str) -> str:
    return "{}_{}_{}_{}_{}".format(
        args.dataset_name,
        args.knowledge_level,
        args.target_class,
        args.agr_name,
        slug,
    )


def sample_output_paths(sample_dir: Path, args, slug: str) -> Dict[str, str]:
    base_name = sample_base_name(args, slug)
    return {
        "target": str(sample_dir / "{}_Target.png".format(base_name)),
        "metrics_csv": str(sample_dir / "{}_all_baselines_metrics.csv".format(base_name)),
        "metrics_json": str(sample_dir / "{}_all_baselines_metrics.json".format(base_name)),
        "comparison_png": str(sample_dir / "{}_all_baselines_comparison.png".format(base_name)),
    }


def rows_have_methods(rows: Sequence[Dict], methods: Sequence[str]) -> bool:
    row_methods = {row.get("method") for row in rows}
    return all(method in row_methods for method in methods)


def done_has_methods(done_path: Path, methods: Sequence[str]) -> bool:
    if not done_path.exists():
        return False
    try:
        payload = load_json(done_path)
    except Exception:
        return False
    if payload.get("state") != "done":
        return False
    return rows_have_methods(payload.get("metrics", []), methods)


def recover_done_from_metrics(
    sample_dir: Path,
    args,
    slug: str,
    methods: Sequence[str],
    sample_order: int,
    dataset_index: Optional[int],
    class_name: str,
) -> bool:
    paths = sample_output_paths(sample_dir, args, slug)
    metrics_json = Path(paths["metrics_json"])
    done_path = sample_dir / "done.json"
    if done_path.exists() or not metrics_json.exists():
        return False
    try:
        rows = load_json(metrics_json)
    except Exception:
        return False
    if not rows_have_methods(rows, methods):
        return False
    atomic_write_json(
        done_path,
        {
            "state": "done",
            "recovered_from_metrics": True,
            "completed_at": now_string(),
            "sample_order": sample_order,
            "dataset_index": dataset_index,
            "class_label": int(args.target_class),
            "class_name": class_name,
            "methods": list(methods),
            "metrics": rows,
            "files": paths,
        },
    )
    return True


def serializable_args(args) -> Dict:
    payload = {}
    for key, value in vars(args).items():
        if key == "fixed_target_images":
            continue
        if isinstance(value, Path):
            payload[key] = str(value)
        else:
            payload[key] = value
    return payload


def resolve_batch_seed(args, batch_root: Path) -> int:
    config_path = batch_root / "batch_config.json"
    if args.resume and args.seed is None and config_path.exists():
        try:
            saved_config = load_json(config_path)
            saved_seed = saved_config.get("args", {}).get("seed")
            if saved_seed is not None:
                return int(saved_seed)
        except Exception:
            pass
    return comparison.resolve_seed(getattr(args, "seed", None))


def aggregate_completed(batch_root: Path, requested_methods: Sequence[str]) -> Dict:
    all_rows = []
    completed_records = []
    for done_path in sorted(batch_root.glob("sample_*/done.json")):
        try:
            done = load_json(done_path)
        except Exception:
            continue
        if done.get("state") != "done":
            continue
        completed_records.append(done)
        for row in done.get("metrics", []):
            merged = {
                "sample_order": done.get("sample_order"),
                "dataset_index": done.get("dataset_index"),
                "class_label": done.get("class_label"),
                "class_name": done.get("class_name"),
            }
            merged.update(row)
            all_rows.append(merged)

    method_to_rows: Dict[str, List[Dict]] = {}
    for row in all_rows:
        method_to_rows.setdefault(row.get("method"), []).append(row)

    ordered_methods = list(requested_methods)
    ordered_methods += sorted(method for method in method_to_rows if method not in ordered_methods)
    summary_rows = []
    for method in ordered_methods:
        rows = method_to_rows.get(method, [])
        if not rows:
            continue
        summary = {
            "method": method,
            "gradient_source": rows[0].get("gradient_source"),
            "sample_count": len(rows),
        }
        for field in NUMERIC_METRIC_FIELDS:
            values = [to_float_or_none(row.get(field)) for row in rows]
            values = [value for value in values if value is not None]
            summary["{}_mean".format(field)] = float(np.mean(values)) if values else None
            summary["{}_std".format(field)] = float(np.std(values)) if values else None
            summary["{}_count".format(field)] = len(values)
        summary_rows.append(summary)

    all_fields = ["sample_order", "dataset_index", "class_label", "class_name"] + METRIC_FIELDS
    write_csv(batch_root / "all_samples_metrics.csv", all_rows, all_fields)

    summary_fields = ["method", "gradient_source", "sample_count"]
    for field in NUMERIC_METRIC_FIELDS:
        summary_fields += ["{}_mean".format(field), "{}_std".format(field), "{}_count".format(field)]
    write_csv(batch_root / "summary_metrics.csv", summary_rows, summary_fields)

    payload = {
        "state": "summary",
        "updated_at": now_string(),
        "batch_dir": str(batch_root),
        "requested_methods": list(requested_methods),
        "completed_sample_count": len(completed_records),
        "metric_row_count": len(all_rows),
        "summary": summary_rows,
    }
    atomic_write_json(batch_root / "summary_metrics.json", payload)
    return payload


def print_summary(summary_payload: Dict) -> None:
    rows = summary_payload.get("summary", [])
    if not rows:
        print("No completed samples to summarize yet.")
        return
    columns = [
        ("method", "method"),
        ("n", "sample_count"),
        ("mse", "mse_mean"),
        ("psnr", "psnr_mean"),
        ("ssim", "ssim_mean"),
        ("lpips", "lpips_mean"),
        ("grad_cos", "grad_cosine_mean"),
        ("sec", "elapsed_sec_mean"),
    ]
    table = []
    for row in rows:
        table.append([comparison.format_value(row.get(key)) for _, key in columns])
    widths = [max(len(title), *(len(item[idx]) for item in table)) for idx, (title, _) in enumerate(columns)]
    print(" | ".join(title.ljust(widths[idx]) for idx, (title, _) in enumerate(columns)))
    print("-+-".join("-" * width for width in widths))
    for row in table:
        print(" | ".join(value.ljust(widths[idx]) for idx, value in enumerate(row)))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = comparison.build_arg_parser()
    parser.description = "Run resumable baseline comparison over all target-class samples."
    parser.set_defaults(methods=DEFAULT_BATCH_METHODS)
    parser.add_argument("--batch-dir", default=None)
    parser.add_argument("--start", type=int, default=0, help="Start offset inside the target-class sample list.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of target-class samples to run.")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument(
        "--fixed-target",
        action="store_true",
        help="Fix each run to one concrete target-class image. Default keeps the original random target-batch behavior.",
    )
    parser.add_argument(
        "--target-index",
        type=int,
        default=None,
        help="Directly fix the target image by dataset index, for example the target_dataset_index saved by Main-Compare-Inversion.py.",
    )
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--summary-every", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_batch(args) -> None:
    if args.output_size != 1:
        raise ValueError("This batch script evaluates one reconstructed target image per run; please keep --output-size 1.")

    methods = comparison.parse_methods(args.methods)
    data_info = comparison.build_data_info(args.dataset_name, args.batch_size, download=not args.no_download)
    train_dataset = data_info["train_dataset_dict"][args.dataset_name]
    target_indices = collect_target_indices(train_dataset, args.target_class)
    class_name = get_class_name(train_dataset, args.target_class)

    if args.target_index is not None:
        if args.target_index < 0 or args.target_index >= len(train_dataset):
            raise ValueError("--target-index {} is outside dataset length {}".format(args.target_index, len(train_dataset)))
        _, direct_label = train_dataset[args.target_index]
        direct_label = int(direct_label.item()) if torch.is_tensor(direct_label) else int(direct_label)
        if direct_label != int(args.target_class):
            raise ValueError(
                "--target-index {} has label {}, expected target class {}".format(
                    args.target_index,
                    direct_label,
                    args.target_class,
                )
            )
        selected_items = [int(args.target_index)]
        args.fixed_target = True
    elif args.fixed_target:
        selected_items = target_indices[args.start :]
        if args.limit is not None:
            selected_items = selected_items[: args.limit]
    else:
        run_count = args.limit if args.limit is not None else len(target_indices)
        selected_items = list(range(args.start, args.start + run_count))

    batch_root = make_batch_root(args, class_name)
    batch_root.mkdir(parents=True, exist_ok=True)
    args.seed = resolve_batch_seed(args, batch_root)
    print("Base seed: {}".format(args.seed))
    atomic_write_json(
        batch_root / "batch_config.json",
        {
            "state": "configured",
            "created_or_updated_at": now_string(),
            "args": serializable_args(args),
            "class_name": class_name,
            "target_class_total": len(target_indices),
            "selected_sample_count": len(selected_items),
            "target_mode": "target_index" if args.target_index is not None else ("fixed" if args.fixed_target else "random"),
            "selected_dataset_indices": selected_items if args.fixed_target else None,
            "selected_run_indices": selected_items if not args.fixed_target else None,
            "methods": methods,
        },
    )

    print("Batch dir:", batch_root)
    print("Dataset/class: {} class {} ({})".format(args.dataset_name, args.target_class, class_name))
    if args.target_index is not None:
        target_mode_text = "fixed dataset index {}".format(args.target_index)
    else:
        target_mode_text = "fixed target image" if args.fixed_target else "random target batch"
    print("Target mode:", target_mode_text)
    print("Selected runs: {} / target-class samples available: {}".format(len(selected_items), len(target_indices)))
    print("Methods:", ",".join(methods))

    if args.dry_run:
        aggregate_completed(batch_root, methods)
        return

    for local_idx, item in enumerate(selected_items, start=1):
        if args.fixed_target:
            sample_order = args.start + local_idx - 1
            dataset_index = int(item)
        else:
            sample_order = int(item)
            dataset_index = None
        slug = sample_slug(sample_order, dataset_index)
        sample_dir = batch_root / slug
        done_path = sample_dir / "done.json"
        status_path = sample_dir / "status.json"
        failed_path = sample_dir / "failed.json"
        interrupted_path = sample_dir / "interrupted.json"

        sample_dir.mkdir(parents=True, exist_ok=True)
        if args.resume:
            recover_done_from_metrics(sample_dir, args, slug, methods, sample_order, dataset_index, class_name)
            if done_has_methods(done_path, methods):
                print("[{}/{}] skip completed {}".format(local_idx, len(selected_items), slug))
                continue

        label_int = int(args.target_class)
        fixed_target_images = None
        if args.fixed_target:
            image, label = train_dataset[dataset_index]
            label_int = int(label.item()) if torch.is_tensor(label) else int(label)
            if label_int != int(args.target_class):
                raise ValueError("Dataset index {} has label {}, expected {}".format(dataset_index, label_int, args.target_class))
            fixed_target_images = image_to_fixed_batch(image)

        sample_args = copy(args)
        sample_args.comparison_dir = str(sample_dir)
        sample_args.result_dir = str(sample_dir / "result")
        sample_args.output_dir = str(sample_dir / "output")
        sample_args.run_name_suffix = slug
        sample_args.fixed_target_images = fixed_target_images
        sample_args.resume_methods = True
        sample_args.seed = int(args.seed) + sample_order

        started_at = now_string()
        atomic_write_json(
            status_path,
            {
                "state": "running",
                "started_at": started_at,
                "sample_order": sample_order,
                "dataset_index": dataset_index,
                "class_label": int(args.target_class),
                "class_name": class_name,
                "methods": methods,
                "seed": sample_args.seed,
            },
        )

        print("[{}/{}] run {} label={} seed={}".format(local_idx, len(selected_items), slug, label_int, sample_args.seed))
        try:
            result = comparison.run_baseline_comparison(sample_args, data_info=data_info)
            done_payload = {
                "state": "done",
                "started_at": started_at,
                "completed_at": now_string(),
                "sample_order": sample_order,
                "dataset_index": dataset_index,
                "class_label": int(args.target_class),
                "class_name": class_name,
                "methods": methods,
                "seed": sample_args.seed,
                "metrics": result["metrics"],
                "files": result["files"],
            }
            atomic_write_json(done_path, done_payload)
            atomic_write_json(status_path, done_payload)
            if failed_path.exists():
                failed_path.unlink()
            if interrupted_path.exists():
                interrupted_path.unlink()
        except KeyboardInterrupt:
            atomic_write_json(
                interrupted_path,
                {
                    "state": "interrupted",
                    "interrupted_at": now_string(),
                    "sample_order": sample_order,
                    "dataset_index": dataset_index,
                    "class_label": int(args.target_class),
                    "class_name": class_name,
                    "methods": methods,
                },
            )
            print("Interrupted at {}. Existing done samples remain resumable.".format(slug))
            break
        except Exception as exc:
            error_payload = {
                "state": "failed",
                "failed_at": now_string(),
                "sample_order": sample_order,
                "dataset_index": dataset_index,
                "class_label": int(args.target_class),
                "class_name": class_name,
                "methods": methods,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            atomic_write_json(failed_path, error_payload)
            atomic_write_json(status_path, error_payload)
            print("[{}/{}] failed {}: {}: {}".format(local_idx, len(selected_items), slug, type(exc).__name__, exc))
            if args.stop_on_error:
                raise
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if args.summary_every > 0 and local_idx % args.summary_every == 0:
            summary_payload = aggregate_completed(batch_root, methods)
            print_summary(summary_payload)

    summary_payload = aggregate_completed(batch_root, methods)
    print("Final summary JSON:", batch_root / "summary_metrics.json")
    print("Final summary CSV:", batch_root / "summary_metrics.csv")
    print("All per-sample rows CSV:", batch_root / "all_samples_metrics.csv")
    print_summary(summary_payload)


if __name__ == "__main__":
    run_batch(build_arg_parser().parse_args())
