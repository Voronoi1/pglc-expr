#!/usr/bin/env python
# coding: utf-8

import argparse
import csv
import contextlib
import json
import math
import os
import random
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from PIL import Image, ImageDraw, ImageFont

import global_var


device = "cuda" if torch.cuda.is_available() else "cpu"
global_var.set_device(device)

from dataset import get_dataset
from ginas_inversion import ginas_gradient_inversion_attack, gradient_cosine_loss
from Main_framework_lib3 import gardient_inversion_attack, gradient_simulate
from model_structure import (
    CalTech256_model_generator,
    Cifar100_model_generator,
    TinyImageNet_model_generator,
)
from utils import cal_LPIPS, cal_PSNR, cal_SSIM, get_logger


IMAGE_SHAPE_DICT = {
    "TinyImageNet": [1, 3, 64, 64],
    "Cifar100": [1, 3, 32, 32],
    "CalTech256": [1, 3, 112, 112],
}

MODEL_GENERATOR_DICT = {
    "TinyImageNet": TinyImageNet_model_generator,
    "Cifar100": Cifar100_model_generator,
    "CalTech256": CalTech256_model_generator,
}

VALID_METHODS = ["DLG", "iDLG", "GI", "GIAS", "OriginalStep3", "GINAS"]
DEFAULT_METHODS = ",".join(VALID_METHODS)

BASELINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline")
IDLG_BASELINE_FILE = os.path.join(BASELINE_DIR, "Improved-Deep-Leakage-from-Gradients", "iDLG.py")
GIAS_BASELINE_DIR = os.path.join(BASELINE_DIR, "gradient-inversion-generative-image-prior")


@dataclass
class AttackResult:
    method: str
    gradient_source: str
    image: torch.Tensor
    elapsed_sec: float
    final_loss: Optional[float] = None
    inferred_label: Optional[int] = None
    note: str = ""


@contextlib.contextmanager
def pushd(path: str):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def import_inversefed():
    if not os.path.isdir(GIAS_BASELINE_DIR):
        raise FileNotFoundError("GIAS baseline repository not found: {}".format(GIAS_BASELINE_DIR))
    if GIAS_BASELINE_DIR not in sys.path:
        sys.path.insert(0, GIAS_BASELINE_DIR)
    import inversefed
    import inversefed.reconstruction_algorithms as reconstruction_algorithms

    return inversefed, reconstruction_algorithms


def inversefed_dataset_key(dataset_name: str, image_shape: Sequence[int]) -> str:
    if dataset_name == "Cifar100":
        return "CIFAR100"
    if dataset_name == "TinyImageNet":
        return "I{}".format(image_shape[-1])
    if dataset_name == "CalTech256":
        return "CA{}".format(image_shape[-1])
    return "{}{}".format(dataset_name, image_shape[-1])


def build_data_info(dataset_name: str, batch_size: int, download: bool = True) -> Dict:
    train_dataset = get_dataset(dataset_name, train=True, transform=None, download=download)
    test_dataset = get_dataset(dataset_name, train=False, transform=None, download=download)
    return {
        "test_dataset_dict": {dataset_name: test_dataset},
        "train_dataset_dict": {dataset_name: train_dataset},
        "test_loader_dict": {
            dataset_name: torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        },
        "train_loader_dict": {
            dataset_name: torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        },
    }


def make_model(dataset_name: str, state_dict: Dict[str, torch.Tensor]) -> nn.Module:
    model = MODEL_GENERATOR_DICT[dataset_name]()
    model.load_state_dict(deepcopy(state_dict))
    model.eval()
    return model.to(device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_seed(seed: Optional[int] = None) -> int:
    if seed is None:
        return int.from_bytes(os.urandom(4), "little")
    return int(seed)


def prepare_gradient(gradient: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    return [item.detach().clone().to(device) for item in gradient]


def total_variation_mean(x: torch.Tensor) -> torch.Tensor:
    dx = torch.mean(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:]))
    dy = torch.mean(torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :]))
    return dx + dy


def box_loss(x: torch.Tensor) -> torch.Tensor:
    return torch.norm(x - x.detach().clamp(0.0, 1.0), p=2)


def cosine_lr(optimizer: torch.optim.Optimizer, base_lr: float, step: int, total_steps: int) -> None:
    if total_steps <= 1:
        lr = base_lr
    else:
        lr = 0.5 * (1.0 + math.cos(math.pi * step / float(total_steps - 1))) * base_lr
    for group in optimizer.param_groups:
        group["lr"] = lr


def gradient_l2_loss(
    current_gradient: Sequence[torch.Tensor],
    target_gradient: Sequence[torch.Tensor],
) -> torch.Tensor:
    loss = 0.0
    for current_grad, target_grad in zip(current_gradient, target_gradient):
        loss = loss + (current_grad - target_grad.to(current_grad.device, current_grad.dtype)).pow(2).sum()
    return loss


def soft_cross_entropy(logits: torch.Tensor, label_logits: torch.Tensor) -> torch.Tensor:
    label_probs = F.softmax(label_logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(label_probs * log_probs).sum(dim=1).mean()


def compute_input_gradient(
    model: nn.Module,
    image: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[List[torch.Tensor], float]:
    model.eval()
    model.zero_grad()
    image = image.detach().clone().to(device)
    labels = labels.detach().clone().long().to(device)
    loss = nn.CrossEntropyLoss()(model(image), labels)
    gradients = torch.autograd.grad(loss, model.parameters(), create_graph=False)
    return prepare_gradient(gradients), float(loss.detach().cpu().item())


def infer_idlg_label(target_gradient: Sequence[torch.Tensor], num_classes: int, fallback_label: int) -> int:
    for grad_tensor in reversed(target_gradient):
        flat = grad_tensor.detach().reshape(-1)
        if flat.numel() == num_classes:
            return int(torch.argmin(flat).detach().cpu().item())
    return int(fallback_label)


def run_official_dlg_idlg(
    method: str,
    dataset_name: str,
    model_state_dict: Dict[str, torch.Tensor],
    target_gradient: Sequence[torch.Tensor],
    target_class: int,
    image_shape: Sequence[int],
    output_size: int,
    config: Dict,
    logger,
    ifprint: bool,
) -> AttackResult:
    if method not in ("DLG", "iDLG"):
        raise ValueError("run_official_dlg_idlg only supports DLG and iDLG.")
    if output_size != 1:
        raise ValueError("The official iDLG script supports the default single-image setting.")
    if not os.path.exists(IDLG_BASELINE_FILE):
        raise FileNotFoundError("Official iDLG baseline file not found: {}".format(IDLG_BASELINE_FILE))

    seed_everything(int(config.get("seed", 0)))
    start_time = time.time()
    model = make_model(dataset_name, model_state_dict)
    target_gradient = prepare_gradient(target_gradient)
    shape = [output_size, *image_shape]
    iterations = int(config.get("num_iterations", 20000))
    lr = float(config.get("lr", 1.0))
    criterion = nn.CrossEntropyLoss().to(device)

    with torch.no_grad():
        num_classes = model(torch.zeros(shape, device=device)).shape[1]

    if method == "iDLG":
        last_weight_min = torch.argmin(torch.sum(target_gradient[-2], dim=-1), dim=-1)
        label_pred = last_weight_min.detach().reshape((1,)).long().to(device).requires_grad_(False)
        inferred_label = int(label_pred.detach().cpu().item())
    else:
        inferred_label = None

    dummy_image = torch.randn(shape, device=device).requires_grad_(True)
    dummy_label = torch.randn((output_size, num_classes), device=device).requires_grad_(True)
    if method == "DLG":
        optimizer = torch.optim.LBFGS([dummy_image, dummy_label], lr=lr)
    else:
        optimizer = torch.optim.LBFGS([dummy_image], lr=lr)
    best_loss = float("inf")
    best_image = None
    final_loss = None

    def closure():
        optimizer.zero_grad()
        model.zero_grad()
        logits = model(dummy_image)
        if method == "DLG":
            label_probs = torch.softmax(dummy_label, dim=-1)
            task_loss = torch.mean(torch.sum(-label_probs * F.log_softmax(logits, dim=-1), dim=-1))
        else:
            task_loss = criterion(logits, label_pred)
        current_gradient = torch.autograd.grad(task_loss, model.parameters(), create_graph=True)
        total_loss = 0.0
        for current_grad, target_grad in zip(current_gradient, target_gradient):
            total_loss = total_loss + ((current_grad - target_grad) ** 2).sum()
        total_loss.backward()
        return total_loss

    for step in range(iterations):
        loss_tensor = optimizer.step(closure)
        final_loss = float(loss_tensor.detach().cpu().item())

        if final_loss < best_loss:
            best_loss = final_loss
            best_image = dummy_image.detach().clone()

        if ifprint and (step % max(1, iterations // 30) == 0 or step == iterations - 1):
            message = "[{} official iDLG.py] iter={} grad_l2={:.8f}".format(method, step, final_loss)
            print(message)
            if logger is not None:
                logger.info(message)

    if best_image is None:
        best_image = dummy_image.detach().clone()
    if method == "DLG":
        inferred_label = int(torch.argmax(dummy_label.detach(), dim=-1)[0].cpu().item())

    return AttackResult(
        method=method,
        gradient_source="clean_aggregated",
        image=best_image.detach().clone().to(device),
        elapsed_sec=time.time() - start_time,
        final_loss=best_loss if math.isfinite(best_loss) else final_loss,
        inferred_label=inferred_label,
        note="official PatrickZH iDLG.py LBFGS adaptation: {}".format(IDLG_BASELINE_FILE),
    )


def run_inversefed_baseline(
    method: str,
    dataset_name: str,
    model_state_dict: Dict[str, torch.Tensor],
    target_gradient: Sequence[torch.Tensor],
    labels: torch.Tensor,
    image_shape: Sequence[int],
    output_size: int,
    config: Dict,
    logger,
    ifprint: bool,
) -> AttackResult:
    if method not in ("GI", "GIAS"):
        raise ValueError("run_inversefed_baseline only supports GI and GIAS.")

    seed_everything(int(config.get("seed", 0)))
    start_time = time.time()
    inversefed, reconstruction_algorithms = import_inversefed()
    dataset_key = inversefed_dataset_key(dataset_name, image_shape)
    reconstruction_algorithms.imsize_dict[dataset_key] = image_shape[-1]

    model = make_model(dataset_name, model_state_dict)
    target_gradient = prepare_gradient(target_gradient)
    labels = labels.detach().clone().long().to(device)
    dm = torch.zeros((image_shape[0], 1, 1), device=device)
    ds = torch.ones((image_shape[0], 1, 1), device=device)

    inversefed_config = reconstruction_algorithms.DEFAULT_CONFIG.copy()
    inversefed_config.update(
        {
            "signed": False,
            "cost_fn": config.get("cost_fn", "sim"),
            "indices": config.get("indices", "def"),
            "weights": config.get("weights", "equal"),
            "lr": float(config.get("lr", 0.1)),
            "optim": config.get("optim", "adam"),
            "restarts": int(config.get("restarts", 1)),
            "max_iterations": int(config.get("num_iterations", 20000)),
            "total_variation": float(config.get("tv_coeff", 1e-4)),
            "bn_stat": float(config.get("bn_stat", 0.0)),
            "image_norm": float(config.get("image_norm", 1e-4)),
            "z_norm": float(config.get("z_norm", 0.0)),
            "group_lazy": float(config.get("group_lazy", 0.0)),
            "init": config.get("init", "randn"),
            "lr_decay": bool(config.get("lr_decay", True)),
            "dataset": dataset_key,
            "generative_model": config.get("generative_model", ""),
            "gen_dataset": config.get("gen_dataset", ""),
            "giml": bool(config.get("giml", False)),
            "gias": bool(config.get("gias", False)),
            "gias_lr": float(config.get("gias_lr", 1e-3)),
            "gias_iterations": int(config.get("gias_iterations", 0)),
        }
    )

    if ifprint:
        print("[{} official inversefed] config={}".format(method, inversefed_config))
    if logger is not None:
        logger.info("[{} official inversefed] config={}".format(method, inversefed_config))

    with pushd(GIAS_BASELINE_DIR):
        reconstructor = inversefed.GradientReconstructor(
            model,
            (dm, ds),
            inversefed_config,
            num_images=output_size,
        )
        final_image, stats = reconstructor.reconstruct(
            target_gradient,
            labels,
            img_shape=tuple(image_shape),
            dryrun=False,
        )

    final_image = final_image.detach().clone().to(device)
    final_loss = None
    if "opt" in stats:
        final_loss = float(stats["opt"])

    if method == "GI":
        note = "official inversefed GradientReconstructor original-space GI/Geiping-style adapter: {}".format(
            GIAS_BASELINE_DIR
        )
    else:
        note = "official ml-postech GIAS inversefed GradientReconstructor generator-prior adapter: {}".format(
            GIAS_BASELINE_DIR
        )

    return AttackResult(
        method=method,
        gradient_source="clean_aggregated",
        image=final_image,
        elapsed_sec=time.time() - start_time,
        final_loss=final_loss,
        note=note,
    )


def run_original_step3(
    dataset_name: str,
    model_state_dict: Dict[str, torch.Tensor],
    poisoned_gradient: Sequence[torch.Tensor],
    target_class: int,
    original_image: torch.Tensor,
    save_name: str,
    image_shape: Sequence[int],
    output_size: int,
    config: Dict,
    result_dir: str,
    output_dir: str,
    logger,
    ifprint: bool,
) -> AttackResult:
    start_time = time.time()
    model = make_model(dataset_name, model_state_dict)
    _, final_image = gardient_inversion_attack(
        model,
        poisoned_gradient,
        target_class,
        original_image,
        save_name,
        logger,
        image_shape=image_shape,
        output_size=output_size,
        epoch_num=int(config.get("epoch_num", 20000)),
        grad_coeff=float(config.get("grad_coeff", 10.0)),
        l2_coeff=float(config.get("l2_coeff", 1e-6)),
        tv_coeff=float(config.get("tv_coeff", 1e-2)),
        clip_coeff=float(config.get("clip_coeff", 1.0)),
        scale_coeff=float(config.get("scale_coeff", 0.1)),
        lr=float(config.get("lr", 1e-1)),
        save_path=result_dir,
        output_path=output_dir,
        only_last=bool(config.get("only_last", True)),
        ifprint=ifprint,
    )
    final_image = final_image.detach().clone().to(device).clamp(0.0, 1.0)
    return AttackResult(
        method="OriginalStep3",
        gradient_source="poisoned",
        image=final_image,
        elapsed_sec=time.time() - start_time,
    )


def run_ginas(
    dataset_name: str,
    model_state_dict: Dict[str, torch.Tensor],
    poisoned_gradient: Sequence[torch.Tensor],
    target_class: int,
    original_image: torch.Tensor,
    save_name: str,
    image_shape: Sequence[int],
    output_size: int,
    config: Dict,
    result_dir: str,
    output_dir: str,
    logger,
    ifprint: bool,
) -> AttackResult:
    start_time = time.time()
    model = make_model(dataset_name, model_state_dict)
    _, final_image, info = ginas_gradient_inversion_attack(
        model,
        poisoned_gradient,
        target_class,
        original_image,
        save_name,
        logger,
        image_shape=image_shape,
        output_size=output_size,
        config=config,
        save_path=result_dir,
        output_path=output_dir,
        ifprint=ifprint,
    )
    final_loss = None
    losses = info.get("losses", {})
    if losses.get("total"):
        final_loss = float(min(losses["total"]))
    return AttackResult(
        method="GINAS",
        gradient_source="poisoned",
        image=final_image.detach().clone().to(device).clamp(0.0, 1.0),
        elapsed_sec=time.time() - start_time,
        final_loss=final_loss,
        note=json.dumps(info.get("search", {}), ensure_ascii=False),
    )


def safe_float(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def safe_image_metrics(image: torch.Tensor, original_image: torch.Tensor) -> Dict[str, Optional[float]]:
    image = image.detach().clone().to(device)
    original_image = original_image.detach().clone().to(device)
    metrics = {
        "mse": float(F.mse_loss(image, original_image).detach().cpu().item()),
        "psnr": None,
        "ssim": None,
        "lpips": None,
    }
    try:
        metrics["psnr"] = safe_float(cal_PSNR(image, original_image))
    except Exception:
        pass
    try:
        metrics["ssim"] = safe_float(cal_SSIM(image, original_image))
    except Exception:
        pass
    try:
        metrics["lpips"] = safe_float(cal_LPIPS(image, original_image))
    except Exception:
        pass
    return metrics


def compute_gradient_metrics(
    model: nn.Module,
    image: torch.Tensor,
    target_gradient: Sequence[torch.Tensor],
    labels: torch.Tensor,
) -> Dict[str, float]:
    model.eval()
    model.zero_grad()
    image = image.detach().clone().to(device)
    labels = labels.detach().clone().long().to(device)
    loss = nn.CrossEntropyLoss()(model(image), labels)
    current_gradient = torch.autograd.grad(loss, model.parameters(), create_graph=False)
    grad_loss = gradient_cosine_loss(current_gradient, target_gradient)
    grad_loss_value = float(grad_loss.detach().cpu().item())
    return {
        "cosine": 1.0 - grad_loss_value,
        "cosine_loss": grad_loss_value,
    }


def evaluate_result(
    result: AttackResult,
    dataset_name: str,
    clean_model_state_dict: Dict[str, torch.Tensor],
    poisoned_model_state_dict: Dict[str, torch.Tensor],
    original_image: torch.Tensor,
    clean_gradient: Sequence[torch.Tensor],
    poisoned_gradient: Sequence[torch.Tensor],
    labels: torch.Tensor,
) -> Dict[str, Optional[float]]:
    clean_model = make_model(dataset_name, clean_model_state_dict)
    poisoned_model = make_model(dataset_name, poisoned_model_state_dict)
    clean_metrics = compute_gradient_metrics(clean_model, result.image, clean_gradient, labels)
    poisoned_metrics = compute_gradient_metrics(poisoned_model, result.image, poisoned_gradient, labels)
    image_metrics = safe_image_metrics(result.image, original_image)
    own_prefix = "clean" if result.gradient_source.startswith("clean") else "poisoned"
    own_metrics = clean_metrics if own_prefix == "clean" else poisoned_metrics

    row = {
        "method": result.method,
        "gradient_source": result.gradient_source,
        "mse": image_metrics["mse"],
        "psnr": image_metrics["psnr"],
        "ssim": image_metrics["ssim"],
        "lpips": image_metrics["lpips"],
        "grad_cosine": own_metrics["cosine"],
        "grad_cosine_loss": own_metrics["cosine_loss"],
        "grad_cosine_to_clean": clean_metrics["cosine"],
        "grad_cosine_loss_to_clean": clean_metrics["cosine_loss"],
        "grad_cosine_to_poisoned": poisoned_metrics["cosine"],
        "grad_cosine_loss_to_poisoned": poisoned_metrics["cosine_loss"],
        "final_loss": result.final_loss,
        "inferred_label": result.inferred_label,
        "elapsed_sec": result.elapsed_sec,
        "note": result.note,
    }
    return row


def save_metrics(rows: List[Dict], csv_path: str, json_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = [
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
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


def tensor_to_pil(image: torch.Tensor, cell_size: int) -> Image.Image:
    image = image.detach().clone().cpu().clamp(0.0, 1.0)
    if image.dim() == 4:
        image = image[0]
    grid = vutils.make_grid(image, normalize=False)
    array = (grid.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    pil_image = Image.fromarray(array)
    return pil_image.resize((cell_size, cell_size), Image.BICUBIC)


def draw_centered_text(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], text: str, font) -> None:
    lines = text.split("\n")
    widths = []
    heights = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])
    total_height = sum(heights) + max(0, len(lines) - 1) * 2
    y = box[1] + max(0, (box[3] - box[1] - total_height) // 2)
    for line, width, height in zip(lines, widths, heights):
        x = box[0] + max(0, (box[2] - box[0] - width) // 2)
        draw.text((x, y), line, fill=(20, 20, 20), font=font)
        y += height + 2


def save_comparison_image(
    original_image: torch.Tensor,
    results: List[AttackResult],
    save_path: str,
    cell_size: int = 128,
) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    entries = [("Target\noriginal", original_image)]
    for result in results:
        entries.append(("{}\n{}".format(result.method, result.gradient_source), result.image))

    label_height = 42
    pad = 10
    width = len(entries) * (cell_size + pad) + pad
    height = label_height + cell_size + 2 * pad
    canvas = Image.new("RGB", (width, height), color=(245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    x = pad
    for label, tensor in entries:
        draw.rounded_rectangle(
            [x - 2, pad - 2, x + cell_size + 2, pad + label_height + cell_size + 2],
            radius=4,
            fill=(255, 255, 255),
            outline=(210, 214, 220),
        )
        draw_centered_text(draw, (x, pad, x + cell_size, pad + label_height), label, font)
        pil_image = tensor_to_pil(tensor, cell_size)
        canvas.paste(pil_image, (x, pad + label_height))
        x += cell_size + pad

    canvas.save(save_path)


def load_saved_result_image(path: str) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def optional_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def format_value(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(value):
        return "-"
    return "{:.6f}".format(value)


def print_metrics_table(rows: List[Dict]) -> None:
    columns = [
        "method",
        "gradient_source",
        "mse",
        "psnr",
        "ssim",
        "lpips",
        "grad_cosine",
        "final_loss",
        "elapsed_sec",
    ]
    formatted = []
    for row in rows:
        formatted.append([format_value(row.get(column)) for column in columns])
    widths = []
    for idx, column in enumerate(columns):
        widths.append(max(len(column), max(len(row[idx]) for row in formatted)))

    header = " | ".join(column.ljust(widths[idx]) for idx, column in enumerate(columns))
    sep = "-+-".join("-" * width for width in widths)
    print(header)
    print(sep)
    for row in formatted:
        print(" | ".join(value.ljust(widths[idx]) for idx, value in enumerate(row)))


def parse_methods(methods: str) -> List[str]:
    parsed = [item.strip() for item in methods.split(",") if item.strip()]
    unknown = [item for item in parsed if item not in VALID_METHODS]
    if unknown:
        raise ValueError("Unknown methods: {}. Valid methods: {}".format(unknown, VALID_METHODS))
    return parsed


def default_poisoning_args() -> Dict:
    return {
        "optimization_round": 1000,
        "threshold": [8e3, 1e2, 3e4],
        "init_value": [1, 0],
        "lr": 1e-7,
        "opt_parameter": "gamma",
    }


def safe_path_part(value) -> str:
    text = str(value)
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in text)


def unique_dir(path: str) -> str:
    candidate = path
    suffix = 1
    while os.path.exists(candidate):
        candidate = "{}_run{:02d}".format(path, suffix)
        suffix += 1
    return candidate


def prepare_output_dirs(args, base_name: str) -> Tuple[str, Dict[str, str]]:
    run_name_suffix = getattr(args, "run_name_suffix", "")
    resume_methods = bool(getattr(args, "resume_methods", False))
    auto_run_dir = bool(getattr(args, "auto_run_dir", True))
    should_make_run_dir = auto_run_dir and not run_name_suffix and not resume_methods

    if should_make_run_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir_name = safe_path_part("{}_{}".format(base_name, timestamp))
        run_dir = unique_dir(os.path.join(args.comparison_dir, "baseline_runs", run_dir_name))
        args.comparison_dir = run_dir
        args.result_dir = os.path.join(run_dir, "result")
        args.output_dir = os.path.join(run_dir, "output")
        base_name = "{}_{}".format(base_name, timestamp)

    os.makedirs(args.comparison_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("./log/S3", exist_ok=True)

    return base_name, {
        "comparison_dir": args.comparison_dir,
        "result_dir": args.result_dir,
        "output_dir": args.output_dir,
    }


def run_baseline_comparison(args, data_info: Optional[Dict] = None) -> Dict:
    methods = parse_methods(args.methods)
    args.seed = resolve_seed(getattr(args, "seed", None))
    seed_everything(args.seed)
    print("Seed: {}".format(args.seed))
    fl_setting = {
        "batch_size": args.batch_size,
        "client_num": args.client_num,
        "malicious_num": args.malicious_num,
    }
    if args.sp:
        fl_setting["target_number"] = args.target_number

    base_name = "{}_{}_{}_{}".format(args.dataset_name, args.knowledge_level, args.target_class, args.agr_name)
    run_name_suffix = getattr(args, "run_name_suffix", "")
    if run_name_suffix:
        base_name = "{}_{}".format(base_name, run_name_suffix)
    base_name, run_dirs = prepare_output_dirs(args, base_name)

    if data_info is None:
        data_info = build_data_info(args.dataset_name, args.batch_size, download=not args.no_download)
    gradient_tuple = gradient_simulate(
        args.dataset_name,
        data_info,
        args.target_class,
        args.knowledge_level,
        args.agr_name,
        fl_setting,
        default_poisoning_args(),
        args.sp,
        return_clean=True,
        fixed_target_images=getattr(args, "fixed_target_images", None),
    )

    if len(gradient_tuple) == 5:
        target_img_batch, _, poisoned_gradient, previous_global_model_state_dict, clean_gradient_info = gradient_tuple
        clean_gradient = prepare_gradient(clean_gradient_info["clean_inference_gradient"])
        clean_previous_global_model_state_dict = clean_gradient_info["clean_previous_global_model_state_dict"]
    else:
        target_img_batch, _, poisoned_gradient, previous_global_model_state_dict = gradient_tuple
        clean_gradient_info = None
        clean_previous_global_model_state_dict = previous_global_model_state_dict
    x, y = target_img_batch
    image_shape = IMAGE_SHAPE_DICT[args.dataset_name][1:]
    original_image = x[0 : args.output_size].detach().clone().to(device)
    if torch.is_tensor(y):
        labels = y[0 : args.output_size].detach().clone().long().to(device)
    else:
        labels = torch.LongTensor(y[0 : args.output_size]).to(device)
    if labels.numel() != args.output_size:
        labels = torch.LongTensor([args.target_class] * args.output_size).to(device)

    clean_model = make_model(args.dataset_name, clean_previous_global_model_state_dict)
    _, clean_loss = compute_input_gradient(clean_model, original_image, labels)
    if clean_gradient_info is None:
        clean_gradient, _ = compute_input_gradient(clean_model, original_image, labels)
    poisoned_gradient = prepare_gradient(poisoned_gradient)
    eval_labels = torch.LongTensor([args.target_class] * args.output_size).to(device)

    target_path = os.path.join(args.comparison_dir, "{}_Target.png".format(base_name))
    result_target_path = os.path.join(args.result_dir, "{}_Target.png".format(base_name))
    vutils.save_image(original_image.detach().cpu(), target_path, normalize=False, scale_each=True, nrow=args.output_size)
    vutils.save_image(
        original_image.detach().cpu(),
        result_target_path,
        normalize=False,
        scale_each=True,
        nrow=args.output_size,
    )
    csv_path = os.path.join(args.comparison_dir, "{}_all_baselines_metrics.csv".format(base_name))
    json_path = os.path.join(args.comparison_dir, "{}_all_baselines_metrics.json".format(base_name))
    png_path = os.path.join(args.comparison_dir, "{}_all_baselines_comparison.png".format(base_name))

    results = []
    rows = []
    resume_methods = bool(getattr(args, "resume_methods", False))
    completed_methods = set()
    if resume_methods and os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as handle:
                saved_rows = json.load(handle)
        except Exception:
            saved_rows = []
        for row in saved_rows:
            method = row.get("method")
            if method not in methods:
                continue
            method_image_path = os.path.join(args.comparison_dir, "{}_{}.png".format(base_name, method))
            if not os.path.exists(method_image_path):
                continue
            resumed_image = load_saved_result_image(method_image_path)
            inferred_label = row.get("inferred_label")
            if inferred_label not in (None, ""):
                inferred_label = int(float(inferred_label))
            results.append(
                AttackResult(
                    method=method,
                    gradient_source=row.get("gradient_source", ""),
                    image=resumed_image,
                    elapsed_sec=optional_float(row.get("elapsed_sec")) or 0.0,
                    final_loss=optional_float(row.get("final_loss")),
                    inferred_label=inferred_label,
                    note=row.get("note", "resumed from saved method output"),
                )
            )
            rows.append(row)
            completed_methods.add(method)
        if completed_methods:
            save_metrics(rows, csv_path, json_path)
            save_comparison_image(original_image, results, png_path, cell_size=args.comparison_cell_size)
            print("Resumed completed methods:", ",".join(method for method in methods if method in completed_methods))

    for method in methods:
        if method in completed_methods:
            print("Skip completed method:", method)
            continue
        logger = get_logger(
            "./log/S3/{}_{}_Comparison.log".format(base_name, method),
            verbosity=1,
            name="{}_{}_Comparison".format(base_name, method),
        )
        if method == "DLG":
            result = run_official_dlg_idlg(
                method,
                args.dataset_name,
                clean_previous_global_model_state_dict,
                clean_gradient,
                args.target_class,
                image_shape,
                args.output_size,
                {
                    "num_iterations": args.baseline_iters,
                    "lr": args.dlg_lr,
                    "seed": args.seed,
                },
                logger,
                args.ifprint,
            )
        elif method == "iDLG":
            result = run_official_dlg_idlg(
                method,
                args.dataset_name,
                clean_previous_global_model_state_dict,
                clean_gradient,
                args.target_class,
                image_shape,
                args.output_size,
                {
                    "num_iterations": args.baseline_iters,
                    "lr": args.idlg_lr,
                    "seed": args.seed,
                },
                logger,
                args.ifprint,
            )
        elif method == "GI":
            result = run_inversefed_baseline(
                method,
                args.dataset_name,
                clean_previous_global_model_state_dict,
                clean_gradient,
                labels,
                image_shape,
                args.output_size,
                {
                    "num_iterations": args.baseline_iters,
                    "lr": args.gi_lr,
                    "cost_fn": "sim",
                    "optim": "adam",
                    "restarts": args.inversefed_restarts,
                    "tv_coeff": args.gi_tv,
                    "bn_stat": args.gi_bn_stat,
                    "image_norm": args.gi_image_norm,
                    "group_lazy": args.gi_group_lazy,
                    "generative_model": "",
                    "gen_dataset": "",
                    "seed": args.seed,
                },
                logger,
                args.ifprint,
            )
        elif method == "GIAS":
            gias_mode = args.gias_mode
            use_stylegan_gias = args.gias_generative_model.startswith("stylegan2")
            use_gias_branch = gias_mode == "gias" or (gias_mode == "auto" and use_stylegan_gias)
            use_giml_branch = gias_mode == "giml" or (gias_mode == "auto" and not use_stylegan_gias)
            result = run_inversefed_baseline(
                method,
                args.dataset_name,
                clean_previous_global_model_state_dict,
                clean_gradient,
                labels,
                image_shape,
                args.output_size,
                {
                    "num_iterations": args.baseline_iters,
                    "lr": args.gias_lr,
                    "cost_fn": args.gias_cost_fn,
                    "optim": "adam",
                    "restarts": args.inversefed_restarts,
                    "tv_coeff": args.gias_tv,
                    "bn_stat": args.gias_bn_stat,
                    "image_norm": args.gias_image_norm,
                    "z_norm": args.gias_z_norm,
                    "group_lazy": args.gias_group_lazy,
                    "generative_model": args.gias_generative_model,
                    "gen_dataset": args.gias_gen_dataset,
                    "giml": use_giml_branch,
                    "gias": use_gias_branch,
                    "gias_lr": args.gias_second_lr,
                    "gias_iterations": args.gias_iters,
                    "seed": args.seed,
                },
                logger,
                args.ifprint,
            )
        elif method == "OriginalStep3":
            result = run_original_step3(
                args.dataset_name,
                previous_global_model_state_dict,
                poisoned_gradient,
                args.target_class,
                original_image,
                "{}_OriginalStep3".format(base_name),
                image_shape,
                args.output_size,
                {
                    "epoch_num": args.original_iters,
                    "lr": 1e-1,
                    "tv_coeff": 1e-2,
                    "grad_coeff": 10.0,
                },
                args.result_dir,
                args.output_dir,
                logger,
                args.ifprint,
            )
        elif method == "GINAS":
            result = run_ginas(
                args.dataset_name,
                previous_global_model_state_dict,
                poisoned_gradient,
                args.target_class,
                original_image,
                "{}_GINAS".format(base_name),
                image_shape,
                args.output_size,
                {
                    "num_iterations": args.ginas_iters,
                    "lr": args.ginas_lr,
                    "search_base_channels": args.ginas_search_base_channels,
                    "train_base_channels": args.ginas_train_base_channels,
                    "search_random_candidates": args.ginas_search_random_candidates,
                    "max_search_candidates": args.ginas_max_search_candidates,
                    "tv_coeff": 1e-4,
                    "save_every": args.save_every,
                    "seed": args.seed,
                },
                args.result_dir,
                args.output_dir,
                logger,
                args.ifprint,
            )
        else:
            continue

        method_image_path = os.path.join(args.comparison_dir, "{}_{}.png".format(base_name, method))
        method_result_path = os.path.join(args.result_dir, "{}_{}.png".format(base_name, method))
        vutils.save_image(result.image.detach().cpu(), method_image_path, normalize=False, scale_each=True, nrow=args.output_size)
        vutils.save_image(result.image.detach().cpu(), method_result_path, normalize=False, scale_each=True, nrow=args.output_size)
        results.append(result)
        row = evaluate_result(
            result,
            args.dataset_name,
            clean_previous_global_model_state_dict,
            previous_global_model_state_dict,
            original_image,
            clean_gradient,
            poisoned_gradient,
            eval_labels,
        )
        rows.append(row)
        save_metrics(rows, csv_path, json_path)
        save_comparison_image(original_image, results, png_path, cell_size=args.comparison_cell_size)
        print("Checkpoint saved after {}: {}".format(method, json_path))

    save_metrics(rows, csv_path, json_path)
    save_comparison_image(original_image, results, png_path, cell_size=args.comparison_cell_size)

    print("Clean target loss on clean pre-aggregation model: {:.6f}".format(clean_loss))
    print_metrics_table(rows)
    print("Saved metrics CSV:", csv_path)
    print("Saved metrics JSON:", json_path)
    print("Saved comparison image:", png_path)

    return {
        "metrics": rows,
        "run_dirs": run_dirs,
        "files": {
            "target": target_path,
            "result_target": result_target_path,
            "metrics_csv": csv_path,
            "metrics_json": json_path,
            "comparison_png": png_path,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run clean-gradient baselines and poisoned-gradient methods.")
    parser.add_argument("--dataset-name", default="Cifar100", choices=sorted(IMAGE_SHAPE_DICT.keys()))
    parser.add_argument("--target-class", type=int, default=0)
    parser.add_argument("--knowledge-level", default="FK")
    parser.add_argument("--agr-name", default="MKrum", choices=["MKrum", "AFA", "Bulyan", "Fang", "Standard"])
    parser.add_argument("--methods", default=DEFAULT_METHODS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--client-num", type=int, default=50)
    parser.add_argument("--malicious-num", type=int, default=10)
    parser.add_argument("--output-size", type=int, default=1)
    parser.add_argument("--baseline-iters", type=int, default=20000)
    parser.add_argument("--original-iters", type=int, default=20000)
    parser.add_argument("--ginas-iters", type=int, default=20000)
    parser.add_argument("--dlg-lr", type=float, default=1.0)
    parser.add_argument("--idlg-lr", type=float, default=1.0)
    parser.add_argument("--gi-lr", type=float, default=1e-1)
    parser.add_argument("--gias-lr", type=float, default=1e-3)
    parser.add_argument("--gias-second-lr", type=float, default=1e-3)
    parser.add_argument("--gias-iters", type=int, default=0)
    parser.add_argument("--ginas-lr", type=float, default=1e-3)
    parser.add_argument("--inversefed-restarts", type=int, default=1)
    parser.add_argument("--gi-tv", type=float, default=1e-4)
    parser.add_argument("--gi-bn-stat", type=float, default=0.0)
    parser.add_argument("--gi-image-norm", type=float, default=1e-4)
    parser.add_argument("--gi-group-lazy", type=float, default=0.0)
    parser.add_argument("--gias-cost-fn", default="sim")
    parser.add_argument("--gias-tv", type=float, default=1e-4)
    parser.add_argument("--gias-bn-stat", type=float, default=0.0)
    parser.add_argument("--gias-image-norm", type=float, default=1e-4)
    parser.add_argument("--gias-z-norm", type=float, default=0.0)
    parser.add_argument("--gias-group-lazy", type=float, default=0.0)
    parser.add_argument("--gias-generative-model", default="DCGAN-untrained")
    parser.add_argument("--gias-gen-dataset", default="C10")
    parser.add_argument("--gias-mode", default="auto", choices=["auto", "gias", "giml", "latent"])
    parser.add_argument("--ginas-search-base-channels", type=int, default=64)
    parser.add_argument("--ginas-train-base-channels", type=int, default=128)
    parser.add_argument("--ginas-search-random-candidates", type=int, default=10)
    parser.add_argument("--ginas-max-search-candidates", type=int, default=18)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None, help="Random by default; set an integer for reproducible runs.")
    parser.add_argument("--comparison-dir", default="./comparison")
    parser.add_argument("--result-dir", default="./result")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--comparison-cell-size", type=int, default=128)
    parser.add_argument("--run-name-suffix", default="")
    parser.add_argument("--auto-run-dir", dest="auto_run_dir", action="store_true", default=True)
    parser.add_argument("--no-auto-run-dir", dest="auto_run_dir", action="store_false")
    parser.add_argument("--resume-methods", action="store_true")
    parser.add_argument("--sp", action="store_true")
    parser.add_argument("--target-number", type=int, default=1)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--ifprint", action="store_true")
    return parser


if __name__ == "__main__":
    run_baseline_comparison(build_arg_parser().parse_args())
