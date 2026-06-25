#!/usr/bin/env python
# coding: utf-8

# Compare the original Step-3 inversion with the new GI-NAS Step-3 inversion.
# This file is standalone and does not modify Main-Inversion.py or the old attack code.

import csv
import json
import os
from datetime import datetime
from copy import deepcopy
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils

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


def build_data_info():
    cifar100_train_dataset = get_dataset("Cifar100", train=True, transform=None, download=True)
    cifar100_test_dataset = get_dataset("Cifar100", train=False, transform=None, download=True)

    tiny_train_dataset = get_dataset("TinyImageNet", train=True, transform=None, download=True)
    tiny_test_dataset = get_dataset("TinyImageNet", train=False, transform=None, download=True)

    caltech_train_dataset = get_dataset("CalTech256", train=True, transform=None, download=True)
    caltech_test_dataset = get_dataset("CalTech256", train=False, transform=None, download=True)

    return {
        "test_dataset_dict": {
            "TinyImageNet": tiny_test_dataset,
            "Cifar100": cifar100_test_dataset,
            "CalTech256": caltech_test_dataset,
        },
        "train_dataset_dict": {
            "TinyImageNet": tiny_train_dataset,
            "Cifar100": cifar100_train_dataset,
            "CalTech256": caltech_train_dataset,
        },
        "test_loader_dict": {
            "TinyImageNet": torch.utils.data.DataLoader(tiny_test_dataset, batch_size=32, shuffle=False),
            "Cifar100": torch.utils.data.DataLoader(cifar100_test_dataset, batch_size=128, shuffle=False),
            "CalTech256": torch.utils.data.DataLoader(caltech_test_dataset, batch_size=16, shuffle=False),
        },
        "train_loader_dict": {
            "TinyImageNet": torch.utils.data.DataLoader(tiny_train_dataset, batch_size=32, shuffle=True),
            "Cifar100": torch.utils.data.DataLoader(cifar100_train_dataset, batch_size=128, shuffle=True),
            "CalTech256": torch.utils.data.DataLoader(caltech_train_dataset, batch_size=16, shuffle=True),
        },
    }


def make_model(dataset_name: str, state_dict: Dict[str, torch.Tensor]) -> nn.Module:
    model = MODEL_GENERATOR_DICT[dataset_name]()
    model.load_state_dict(deepcopy(state_dict))
    model.eval()
    return model


def compute_gradient_metrics(
    model: nn.Module,
    image: torch.Tensor,
    target_gradient: Sequence[torch.Tensor],
    target_class: int,
) -> Dict[str, float]:
    model.eval()
    model.zero_grad()
    image = image.detach().clone().to(device)
    label = torch.LongTensor([target_class] * image.shape[0]).to(device)
    loss = nn.CrossEntropyLoss()(model(image), label)
    current_gradient = torch.autograd.grad(loss, model.parameters(), create_graph=False)
    grad_cosine_loss = gradient_cosine_loss(current_gradient, target_gradient)
    grad_cosine = 1.0 - float(grad_cosine_loss.detach().cpu().item())
    return {
        "grad_cosine": grad_cosine,
        "grad_cosine_loss": float(grad_cosine_loss.detach().cpu().item()),
    }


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
        metrics["psnr"] = float(cal_PSNR(image, original_image).detach().cpu().item())
    except Exception:
        pass

    try:
        metrics["ssim"] = float(cal_SSIM(image, original_image).detach().cpu().item())
    except Exception:
        pass

    try:
        metrics["lpips"] = float(cal_LPIPS(image, original_image).detach().cpu().item())
    except Exception:
        pass

    return metrics


def evaluate_reconstruction(
    method_name: str,
    model: nn.Module,
    image: torch.Tensor,
    original_image: torch.Tensor,
    target_gradient: Sequence[torch.Tensor],
    target_class: int,
) -> Dict[str, Optional[float]]:
    metrics = {"method": method_name}
    metrics.update(safe_image_metrics(image, original_image))
    metrics.update(compute_gradient_metrics(model, image, target_gradient, target_class))
    return metrics


def save_metrics(metrics, csv_path: str, json_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = [
        "method",
        "mse",
        "psnr",
        "ssim",
        "lpips",
        "grad_cosine",
        "grad_cosine_loss",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics:
            writer.writerow({field: row.get(field) for field in fieldnames})

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)


def safe_filename_part(value) -> str:
    text = str(value)
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in text)


def make_run_base_name(
    dataset_name: str,
    knowledge_level: str,
    target_class: int,
    agr_name: str,
    target_metadata: Optional[Dict] = None,
) -> str:
    target_index = None
    if target_metadata is not None:
        target_index = target_metadata.get("target_dataset_index")
    index_part = "idx_{}".format(target_index if target_index is not None else "unknown")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base_name = "{}_{}_{}_{}_{}_{}".format(
        dataset_name,
        knowledge_level,
        target_class,
        agr_name,
        safe_filename_part(index_part),
        timestamp,
    )
    return make_unique_base_name(base_name)


def make_unique_base_name(base_name: str) -> str:
    output_templates = [
        ("./comparison", "{}_metrics.csv"),
        ("./comparison", "{}_metrics.json"),
        ("./comparison", "{}_Target.png"),
        ("./result", "{}_comparison.png"),
        ("./result", "{}_OriginalStep3.png"),
        ("./result", "{}_GINAS.png"),
        ("./output", "{}_OriginalStep3_Original.png"),
        ("./output", "{}_GINAS_00001.png"),
        ("./log/S3", "{}_OriginalStep3_Inversion.log"),
        ("./log/S3", "{}_GINAS_Inversion.log"),
    ]
    candidate = base_name
    suffix = 1
    while any(os.path.exists(os.path.join(folder, template.format(candidate))) for folder, template in output_templates):
        candidate = "{}_run{:02d}".format(base_name, suffix)
        suffix += 1
    return candidate


def tensor_to_pil_image(tensor: torch.Tensor) -> Image.Image:
    image = tensor.detach().cpu()
    if image.dim() == 4:
        image = image[0]
    image = image.clamp(0.0, 1.0)
    if image.shape[0] == 1:
        array = (image.squeeze(0).numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(array, mode="L").convert("RGB")
    array = (image[:3].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def load_font(size: int) -> ImageFont.ImageFont:
    font_candidates = [
        "arial.ttf",
        "DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ]
    for font_path in font_candidates:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    if hasattr(draw, "textbbox"):
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    return draw.textsize(text, font=font)


def draw_centered_multiline(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    lines = str(text).splitlines()
    line_gap = 4
    sizes = [text_size(draw, line, font) for line in lines]
    total_height = sum(height for _, height in sizes) + line_gap * max(0, len(lines) - 1)
    y = y0 + max(0, (y1 - y0 - total_height) // 2)
    for line, (width, height) in zip(lines, sizes):
        x = x0 + max(0, (x1 - x0 - width) // 2)
        draw.text((x, y), line, font=font, fill=fill)
        y += height + line_gap


def save_comparison_image(
    original_image: torch.Tensor,
    original_inversion: torch.Tensor,
    ginas_inversion: torch.Tensor,
    save_path: str,
    target_index: Optional[int] = None,
    target_label: Optional[int] = None,
) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cell_size = 160
    label_height = 54
    title_height = 34
    margin = 16
    gap = 14
    image_resample = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST

    images = [
        tensor_to_pil_image(original_image).resize((cell_size, cell_size), image_resample),
        tensor_to_pil_image(original_inversion).resize((cell_size, cell_size), image_resample),
        tensor_to_pil_image(ginas_inversion).resize((cell_size, cell_size), image_resample),
    ]
    index_text = target_index if target_index is not None else "unknown"
    label_text = target_label if target_label is not None else "unknown"
    labels = [
        "Original\nidx={} label={}".format(index_text, label_text),
        "OriginalStep3",
        "GINAS",
    ]

    width = margin * 2 + cell_size * 3 + gap * 2
    height = margin * 2 + title_height + label_height + cell_size
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(16)
    label_font = load_font(15)
    draw_centered_multiline(
        draw,
        (margin, margin, width - margin, margin + title_height),
        "Main-Compare-Inversion  target_idx={}".format(index_text),
        title_font,
        (20, 20, 20),
    )

    y_label = margin + title_height
    y_image = y_label + label_height
    for col, (image, label) in enumerate(zip(images, labels)):
        x = margin + col * (cell_size + gap)
        draw.rectangle((x, y_label, x + cell_size, y_label + label_height), fill=(244, 246, 248))
        draw_centered_multiline(
            draw,
            (x + 4, y_label + 4, x + cell_size - 4, y_label + label_height - 4),
            label,
            label_font,
            (20, 20, 20),
        )
        canvas.paste(image, (x, y_image))
        draw.rectangle((x, y_image, x + cell_size - 1, y_image + cell_size - 1), outline=(170, 170, 170), width=1)

    canvas.save(save_path)


def compare_original_and_ginas(
    dataset_name: str,
    target_class: int,
    knowledge_level: str,
    agr_name: str,
    gradient_tuple,
    original_config: Optional[Dict] = None,
    ginas_config: Optional[Dict] = None,
    output_size: int = 1,
    ifprint: bool = True,
    target_metadata: Optional[Dict] = None,
):
    original_config = original_config or {}
    ginas_config = ginas_config or {}

    os.makedirs("./result", exist_ok=True)
    os.makedirs("./output", exist_ok=True)
    os.makedirs("./comparison", exist_ok=True)
    os.makedirs("./log/S3", exist_ok=True)

    target_img_batch, _, inference_gradient, previous_global_model_state_dict = gradient_tuple
    x, _ = target_img_batch
    image_shape = IMAGE_SHAPE_DICT[dataset_name][1:]
    original_image = x[0:output_size].detach().clone().to(device)

    base_name = make_run_base_name(dataset_name, knowledge_level, target_class, agr_name, target_metadata)
    original_save_name = "{}_OriginalStep3".format(base_name)
    ginas_save_name = "{}_GINAS".format(base_name)
    target_index = None
    target_label = None
    if target_metadata is not None:
        target_index = target_metadata.get("target_dataset_index")
        target_label = target_metadata.get("target_label")
    target_png_path = "./comparison/{}_Target.png".format(base_name)

    vutils.save_image(
        original_image.reshape(output_size, *image_shape),
        target_png_path,
        normalize=False,
        scale_each=True,
        nrow=output_size,
    )

    original_logger = get_logger(
        "./log/S3/{}_OriginalStep3_Inversion.log".format(base_name),
        verbosity=1,
        name="{}_OriginalStep3_Inversion".format(base_name),
    )
    ginas_logger = get_logger(
        "./log/S3/{}_GINAS_Inversion.log".format(base_name),
        verbosity=1,
        name="{}_GINAS_Inversion".format(base_name),
    )

    original_model = make_model(dataset_name, previous_global_model_state_dict)
    _, original_final = gardient_inversion_attack(
        original_model,
        inference_gradient,
        target_class,
        original_image,
        original_save_name,
        original_logger,
        image_shape=image_shape,
        output_size=output_size,
        epoch_num=original_config.get("epoch_num", 20000),
        grad_coeff=original_config.get("grad_coeff", 10),
        l2_coeff=original_config.get("l2_coeff", 1e-6),
        tv_coeff=original_config.get("tv_coeff", 1e-2),
        clip_coeff=original_config.get("clip_coeff", 1.0),
        scale_coeff=original_config.get("scale_coeff", 0.1),
        lr=original_config.get("lr", 1e-1),
        save_path="./result/",
        only_last=original_config.get("only_last", True),
        ifprint=ifprint,
    )
    original_final = original_final.detach().clone().to(device)
    original_result_path = "./result/{}.png".format(original_save_name)
    vutils.save_image(
        original_final.reshape(output_size, *image_shape),
        original_result_path,
        normalize=False,
        scale_each=True,
        nrow=max(1, min(4, output_size)),
    )

    ginas_model = make_model(dataset_name, previous_global_model_state_dict)
    _, ginas_final, ginas_info = ginas_gradient_inversion_attack(
        ginas_model,
        inference_gradient,
        target_class,
        original_image,
        ginas_save_name,
        ginas_logger,
        image_shape=image_shape,
        output_size=output_size,
        config=ginas_config,
        save_path="./result/",
        output_path="./output/",
        ifprint=ifprint,
    )
    ginas_final = ginas_final.detach().clone().to(device)
    ginas_result_path = "./result/{}.png".format(ginas_save_name)

    eval_model = make_model(dataset_name, previous_global_model_state_dict)
    metrics = [
        evaluate_reconstruction(
            "OriginalStep3",
            eval_model,
            original_final,
            original_image,
            inference_gradient,
            target_class,
        ),
        evaluate_reconstruction(
            "GINAS",
            eval_model,
            ginas_final,
            original_image,
            inference_gradient,
            target_class,
        ),
    ]

    csv_path = "./comparison/{}_metrics.csv".format(base_name)
    json_path = "./comparison/{}_metrics.json".format(base_name)
    png_path = "./result/{}_comparison.png".format(base_name)
    save_metrics(metrics, csv_path, json_path)
    if target_metadata is not None:
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "run_name": base_name,
                    "target_metadata": target_metadata,
                    "metrics": metrics,
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
    save_comparison_image(
        original_image,
        original_final,
        ginas_final,
        png_path,
        target_index=target_index,
        target_label=target_label,
    )

    summary = {
        "run_name": base_name,
        "target_metadata": target_metadata,
        "metrics": metrics,
        "ginas_search": ginas_info.get("search", {}),
        "files": {
            "target_png": target_png_path,
            "metrics_csv": csv_path,
            "metrics_json": json_path,
            "comparison_png": png_path,
            "original_step3_png": original_result_path,
            "ginas_png": ginas_result_path,
        },
    }

    if ifprint:
        print("Comparison metrics:")
        for row in metrics:
            print(row)
        print("Saved:", summary["files"])

    return summary


def run_default_cifar100_mkrum_comparison():
    fl_setting = {
        "batch_size": 32,
        "client_num": 50,
        "malicious_num": 10,
    }
    target_class = 0
    dataset_name = "Cifar100"
    knowledge_level = "FK"
    agr_name = "MKrum"
    agr_attack_setting_dict = {
        "optimization_round": 1000,
        "threshold": [8e3, 1e2, 3e4],
        "init_value": [1, 0],
        "lr": 1e-7,
        "opt_parameter": "gamma",
    }
    sp = False

    data_info = build_data_info()
    gradient_tuple = gradient_simulate(
        dataset_name,
        data_info,
        target_class,
        knowledge_level,
        agr_name,
        fl_setting,
        agr_attack_setting_dict,
        sp,
        return_metadata=True,
    )
    target_metadata = None
    if len(gradient_tuple) == 5:
        target_metadata = gradient_tuple[-1]
        gradient_tuple = gradient_tuple[:-1]

    original_config = {
        "epoch_num": 20000,
        "lr": 1e-1,
        "tv_coeff": 1e-2,
        "grad_coeff": 10,
    }
    ginas_config = {
        "num_iterations": 20000,
        "lr": 1e-3,
        "search_base_channels": 64,
        "train_base_channels": 128,
        "search_random_candidates": 10,
        "max_search_candidates": 18,
        "tv_coeff": 1e-4,
        "save_every": 100,
        "seed": 0,
    }

    return compare_original_and_ginas(
        dataset_name,
        target_class,
        knowledge_level,
        agr_name,
        gradient_tuple,
        original_config=original_config,
        ginas_config=ginas_config,
        output_size=1,
        ifprint=True,
        target_metadata=target_metadata,
    )


if __name__ == "__main__":
    run_default_cifar100_mkrum_comparison()
