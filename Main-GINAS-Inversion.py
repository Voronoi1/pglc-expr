#!/usr/bin/env python
# coding: utf-8

# Main - Step 3 alternative: GI-NAS style inversion.
# This entry point keeps the original Main-Inversion.py path untouched.

import torch

import global_var


device = "cuda" if torch.cuda.is_available() else "cpu"
global_var.set_device(device)

from dataset import get_dataset
from Main_framework_lib3 import gradient_simulate
from ginas_inversion import inversion_ginas


def build_data_info():
    cifar100_train_dataset = get_dataset("Cifar100", train=True, transform=None, download=True)
    cifar100_test_dataset = get_dataset("Cifar100", train=False, transform=None, download=True)

    cifar100_train_loader = torch.utils.data.DataLoader(
        cifar100_train_dataset,
        batch_size=128,
        shuffle=True,
    )
    cifar100_test_loader = torch.utils.data.DataLoader(
        cifar100_test_dataset,
        batch_size=128,
        shuffle=False,
    )

    tiny_train_dataset = get_dataset("TinyImageNet", train=True, transform=None, download=True)
    tiny_test_dataset = get_dataset("TinyImageNet", train=False, transform=None, download=True)

    tiny_train_loader = torch.utils.data.DataLoader(tiny_train_dataset, batch_size=32, shuffle=True)
    tiny_test_loader = torch.utils.data.DataLoader(tiny_test_dataset, batch_size=32, shuffle=False)

    caltech_train_dataset = get_dataset("CalTech256", train=True, transform=None, download=True)
    caltech_test_dataset = get_dataset("CalTech256", train=False, transform=None, download=True)

    caltech_train_loader = torch.utils.data.DataLoader(caltech_train_dataset, batch_size=16, shuffle=True)
    caltech_test_loader = torch.utils.data.DataLoader(caltech_test_dataset, batch_size=16, shuffle=False)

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
            "TinyImageNet": tiny_test_loader,
            "Cifar100": cifar100_test_loader,
            "CalTech256": caltech_test_loader,
        },
        "train_loader_dict": {
            "TinyImageNet": tiny_train_loader,
            "Cifar100": cifar100_train_loader,
            "CalTech256": caltech_train_loader,
        },
    }


def run_default_cifar100_mkrum():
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
    return inversion_ginas(
        dataset_name,
        target_class,
        knowledge_level,
        agr_name,
        gradient_tuple,
        ginas_config=ginas_config,
        output_size=1,
        ifprint=True,
    )


if __name__ == "__main__":
    run_default_cifar100_mkrum()
