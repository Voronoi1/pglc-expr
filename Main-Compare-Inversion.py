#!/usr/bin/env python
# coding: utf-8

# Compare the original Step-3 inversion with the new GI-NAS Step-3 inversion.
# This file is standalone and does not modify Main-Inversion.py or the old attack code.

import csv
import json
import os
from copy import deepcopy
from typing import Dict, Optional, Sequence, Tuple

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


def save_comparison_image(
    original_image: torch.Tensor,
    original_inversion: torch.Tensor,
    ginas_inversion: torch.Tensor,
    save_path: str,
) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    images = torch.cat(
        [
            original_image.detach().cpu(),
            original_inversion.detach().cpu(),
            ginas_inversion.detach().cpu(),
        ],
        dim=0,
    )
    vutils.save_image(images, save_path, normalize=False, scale_each=True, nrow=3)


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

    base_name = "{}_{}_{}_{}".format(dataset_name, knowledge_level, target_class, agr_name)
    original_save_name = "{}_OriginalStep3".format(base_name)
    ginas_save_name = "{}_GINAS".format(base_name)

    vutils.save_image(
        original_image.reshape(output_size, *image_shape),
        "./comparison/{}_Target.png".format(base_name),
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
    png_path = "./comparison/{}_comparison.png".format(base_name)
    save_metrics(metrics, csv_path, json_path)
    save_comparison_image(original_image, original_final, ginas_final, png_path)

    summary = {
        "metrics": metrics,
        "ginas_search": ginas_info.get("search", {}),
        "files": {
            "metrics_csv": csv_path,
            "metrics_json": json_path,
            "comparison_png": png_path,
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
    )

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
    )


if __name__ == "__main__":
    run_default_cifar100_mkrum_comparison()
