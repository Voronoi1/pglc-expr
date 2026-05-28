#!/usr/bin/env python
# coding: utf-8

import argparse
import os
import random

import torch
import torch.nn as nn
import torchvision.utils as vutils

import global_var


device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_printoptions(8, sci_mode=True)
global_var.set_device(device)

print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


from dataset import get_dataset
from gradinvdiff_lite import GradInvDiffLite, gradient_tuple_to_named_dict
from Main_framework_lib3 import (
    clip_loss,
    gradient_simulate,
    l2_norm,
    lr_cosine_policy,
    scale_loss,
    total_variation,
)
from model_structure import (
    CalTech256_model_generator,
    Cifar100_model_generator,
    TinyImageNet_model_generator,
)
from utils import cal_LPIPS, cal_PSNR, cal_SSIM, get_logger
from Main_framework_utils import eval_image


def load_datasets():
    cifar_train = get_dataset("Cifar100", train=True, transform=None, download=True)
    cifar_test = get_dataset("Cifar100", train=False, transform=None, download=True)
    tiny_train = get_dataset("TinyImageNet", train=True, transform=None, download=True)
    tiny_test = get_dataset("TinyImageNet", train=False, transform=None, download=True)
    caltech_train = get_dataset("CalTech256", train=True, transform=None, download=True)
    caltech_test = get_dataset("CalTech256", train=False, transform=None, download=True)

    return {
        "train_dataset_dict": {
            "Cifar100": cifar_train,
            "TinyImageNet": tiny_train,
            "CalTech256": caltech_train,
        },
        "test_dataset_dict": {
            "Cifar100": cifar_test,
            "TinyImageNet": tiny_test,
            "CalTech256": caltech_test,
        },
        "train_loader_dict": {
            "Cifar100": torch.utils.data.DataLoader(cifar_train, batch_size=128, shuffle=True),
            "TinyImageNet": torch.utils.data.DataLoader(tiny_train, batch_size=32, shuffle=True),
            "CalTech256": torch.utils.data.DataLoader(caltech_train, batch_size=16, shuffle=True),
        },
        "test_loader_dict": {
            "Cifar100": torch.utils.data.DataLoader(cifar_test, batch_size=128, shuffle=False),
            "TinyImageNet": torch.utils.data.DataLoader(tiny_test, batch_size=32, shuffle=False),
            "CalTech256": torch.utils.data.DataLoader(caltech_test, batch_size=16, shuffle=False),
        },
    }


def _selection_score(psnr_value, lpips_value, ssim_value, metric="hybrid"):
    if metric == "psnr":
        return psnr_value
    if metric == "lpips":
        return -lpips_value
    if metric == "ssim":
        return ssim_value
    return psnr_value + 10.0 * ssim_value - 5.0 * lpips_value


def warm_start_refine_attack(
    model,
    gradient,
    target_class,
    original_input,
    init_image,
    save_name,
    logger,
    image_shape,
    output_size=1,
    epoch_num=20000,
    grad_coeff=10.0,
    l2_coeff=1e-6,
    tv_coeff=1e-2,
    clip_coeff=1.0,
    scale_coeff=0.1,
    lr=5e-2,
    save_path="./result/",
    output_path="./output/",
    ifprint=False,
    eval_interval=100,
    selection_metric="psnr",
    early_stop_patience=None,
    min_delta=1e-4,
):
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(output_path, exist_ok=True)

    vutils.save_image(
        original_input,
        os.path.join(output_path, save_name + "_Original.png"),
        normalize=False,
        scale_each=True,
        nrow=int(4),
    )

    criterion = nn.CrossEntropyLoss()
    shape = [output_size, *image_shape]

    random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    model.zero_grad()
    model.eval()
    dL_dW = gradient

    init_tensor = init_image.detach().clone().to(device)
    if tuple(init_tensor.shape) != tuple(shape):
        raise ValueError(
            "init_image shape {} does not match required shape {}".format(
                tuple(init_tensor.shape), tuple(shape)
            )
        )
    dummy_data = init_tensor.requires_grad_(True)
    dummy_label = torch.LongTensor([target_class] * output_size).to(device)
    original_input = original_input.detach().clone().to(device)

    optimizer = torch.optim.Adam([dummy_data], lr=lr, betas=[0.5, 0.9], eps=1e-8)
    lr_scheduler = lr_cosine_policy(lr, 50, epoch_num)

    history = []
    best_output = dummy_data.detach().clone()
    best_iter = 0
    best_score = float("-inf")
    no_improve_count = 0

    for t in range(epoch_num):
        lr_scheduler(optimizer, t, t)
        optimizer.zero_grad()
        model.zero_grad()

        dummy_pred = model(dummy_data)
        loss = criterion(dummy_pred, dummy_label)
        dummy_dL_dW = torch.autograd.grad(loss, model.parameters(), create_graph=True)

        loss_grad = 0.0
        pnorm = [0.0, 0.0]
        for gx, gy in zip(dummy_dL_dW, dL_dW):
            loss_grad -= (gx * gy).sum()
            pnorm[0] += gx.pow(2).sum()
            pnorm[1] += gy.pow(2).sum()

        loss_grad = 1 + loss_grad / pnorm[0].sqrt() / pnorm[1].sqrt()
        loss_tv = total_variation(dummy_data)
        loss_l2 = l2_norm(dummy_data)
        loss_clip = clip_loss(dummy_data)
        loss_scale = scale_loss(dummy_data)

        loss_aux = (
            l2_coeff * loss_l2
            + tv_coeff * loss_tv
            + clip_coeff * loss_clip
            + scale_coeff * loss_scale
        )

        total_loss = grad_coeff * loss_grad + loss_aux
        total_loss.backward(retain_graph=True)
        optimizer.step()

        with torch.no_grad():
            dummy_data.data.clamp_(0.0, 1.0)

        if (t + 1) % eval_interval == 0 or t == 0 or t == epoch_num - 1:
            psnr_value = float(cal_PSNR(dummy_data, original_input))
            lpips_value = float(cal_LPIPS(dummy_data, original_input))
            ssim_value = float(cal_SSIM(dummy_data, original_input))
            current_score = _selection_score(
                psnr_value, lpips_value, ssim_value, metric=selection_metric
            )

            if current_score > best_score + min_delta:
                best_score = current_score
                best_iter = t
                best_output = dummy_data.detach().clone()
                no_improve_count = 0
            else:
                no_improve_count += 1

            if ifprint:
                print("------------------Current Iter %d----------------" % t)
                print("Grad Loss: %.4f" % loss_grad)
                print("TV Loss: %.4f" % loss_tv)
                print("L2 Loss: %.4f" % loss_l2)
                print("Clip Loss: %.4f" % loss_clip)
                print("Scale Loss: %.4f" % loss_scale)
                print("AUX Loss: %.4f" % loss_aux)
                print("Total Loss: %.4f" % total_loss)
                print(
                    "Best %s Score: %.6f (iter=%d)"
                    % (selection_metric, best_score, best_iter)
                )
                print("#######Eval#######")
                print("-----Target 0-----")
                print("PSNR: %.8f" % psnr_value)
                print("LPIPS: %.8f" % lpips_value)
                print("SSIM: %.8f" % ssim_value)

            if logger is not None:
                logger.info("------------------Current Iter %d----------------" % t)
                logger.info("Grad Loss: %.4f" % loss_grad)
                logger.info("TV Loss: %.4f" % loss_tv)
                logger.info("L2 Loss: %.4f" % loss_l2)
                logger.info("Clip Loss: %.4f" % loss_clip)
                logger.info("Scale Loss: %.4f" % loss_scale)
                logger.info("AUX Loss: %.4f" % loss_aux)
                logger.info("Total Loss: %.4f" % total_loss)
                logger.info(
                    "Best %s Score: %.6f (iter=%d)"
                    % (selection_metric, best_score, best_iter)
                )
                logger.info("#######Eval#######")
                logger.info("-----Target 0-----")
                logger.info("PSNR: %.8f" % psnr_value)
                logger.info("LPIPS: %.8f" % lpips_value)
                logger.info("SSIM: %.8f" % ssim_value)

            history.append(dummy_data.detach().cpu())
            vutils.save_image(
                dummy_data.reshape([*shape]),
                os.path.join(output_path, save_name + "_{}.png".format(t)),
                normalize=False,
                scale_each=True,
                nrow=int(4),
            )

            if early_stop_patience is not None and no_improve_count >= early_stop_patience:
                message = (
                    "[EarlyStop] Stop at iter {}. Best score {:.6f} observed at iter {}."
                    .format(t, best_score, best_iter)
                )
                print(message)
                if logger is not None:
                    logger.info(message)
                break

    final_output = dummy_data.detach().clone()

    return history, best_output, final_output, {
        "best_iter": best_iter,
        "best_score": best_score,
        "selection_metric": selection_metric,
    }


def run_gradinvdiff_lite_refine(
    dataset_name="Cifar100",
    target_class=0,
    knowledge_level="FK",
    agr_name="MKrum",
    fl_setting=None,
    agr_attack_setting_dict=None,
    lite_config=None,
    refine_config=None,
):
    if fl_setting is None:
        fl_setting = {
            "batch_size": 32,
            "client_num": 50,
            "malicious_num": 10,
        }
    if agr_attack_setting_dict is None:
        agr_attack_setting_dict = {
            "optimization_round": 1000,
            "threshold": [8e3, 1e2, 3e4],
            "init_value": [1, 0],
            "lr": 1e-7,
            "opt_parameter": "gamma",
        }
    if lite_config is None:
        lite_config = {}
    if refine_config is None:
        refine_config = {}

    os.makedirs("./result", exist_ok=True)
    os.makedirs("./output", exist_ok=True)
    os.makedirs("./log/S3", exist_ok=True)

    data_info = load_datasets()

    print("\n" + "=" * 70)
    print("PGLC Step-3 Replacement: GradInvDiff-lite + Original Refine")
    print("=" * 70)
    print(f"Dataset: {dataset_name}")
    print(f"Target Class: {target_class}")
    print(f"Knowledge Level: {knowledge_level}")
    print(f"AGR Method: {agr_name}")
    print(f"FL Settings: {fl_setting}")
    print("=" * 70 + "\n")

    print("[Phase 1] Simulating gradient with the original pipeline...")
    gradient_tuple = gradient_simulate(
        dataset_name,
        data_info,
        target_class,
        knowledge_level,
        agr_name,
        fl_setting,
        agr_attack_setting_dict,
        False,
    )

    model_generator_dict = {
        "TinyImageNet": TinyImageNet_model_generator,
        "Cifar100": Cifar100_model_generator,
        "CalTech256": CalTech256_model_generator,
    }
    image_shape_dict = {
        "TinyImageNet": (3, 64, 64),
        "Cifar100": (3, 32, 32),
        "CalTech256": (3, 112, 112),
    }

    target_img_batch, _, inference_gradient, previous_global_model_state_dict = gradient_tuple
    model = model_generator_dict[dataset_name]()
    model.load_state_dict(previous_global_model_state_dict)
    model.eval()

    X, _ = target_img_batch
    original_image = X[0:1].to(device)
    save_name = f"{dataset_name}_{knowledge_level}_{target_class}_{agr_name}_GradLiteRefine"

    vutils.save_image(
        original_image,
        f"./result/{save_name}_Original.png",
        normalize=False,
        scale_each=True,
        nrow=1,
    )

    print("\n[Phase 2] Generating initial reconstruction with GradInvDiff-lite...")
    target_gradient = gradient_tuple_to_named_dict(model, inference_gradient)
    lite_logger = get_logger(
        f"./log/S3/{save_name}_Lite.log",
        verbosity=1,
        name=f"{save_name}_Lite",
    )
    lite_attacker = GradInvDiffLite(
        model=model,
        image_shape=image_shape_dict[dataset_name],
        config=lite_config,
    )
    lite_history, init_image, lite_losses = lite_attacker.attack(
        target_gradient=target_gradient,
        target_class=target_class,
        original_image=original_image,
        save_name=save_name,
        output_dir="./output",
        result_dir="./result",
        logger=lite_logger,
        show_progress=True,
    )

    vutils.save_image(
        init_image,
        f"./result/{save_name}_InitFromGradLite.png",
        normalize=False,
        scale_each=True,
        nrow=1,
    )

    print("\n[Phase 3] Refining with the original optimizer from GradInvDiff-lite initialization...")
    refine_logger = get_logger(
        f"./log/S3/{save_name}_Refine.log",
        verbosity=1,
        name=f"{save_name}_Refine",
    )

    refine_epoch_num = refine_config.get("epoch_num", 20000)
    refine_lr = refine_config.get("lr", 5e-2)
    refine_tv_coeff = refine_config.get("tv_coeff", 1e-2)
    refine_grad_coeff = refine_config.get("grad_coeff", 10)
    refine_eval_interval = refine_config.get("eval_interval", 100)
    refine_selection_metric = refine_config.get("selection_metric", "psnr")
    refine_early_stop_patience = refine_config.get("early_stop_patience")
    refine_min_delta = refine_config.get("min_delta", 1e-4)

    refine_history, reconstructed_best, reconstructed_final, refine_info = warm_start_refine_attack(
        model=model,
        gradient=inference_gradient,
        target_class=target_class,
        original_input=original_image,
        init_image=init_image.detach().clone(),
        save_name=save_name,
        logger=refine_logger,
        image_shape=image_shape_dict[dataset_name],
        epoch_num=refine_epoch_num,
        lr=refine_lr,
        tv_coeff=refine_tv_coeff,
        grad_coeff=refine_grad_coeff,
        ifprint=True,
        eval_interval=refine_eval_interval,
        selection_metric=refine_selection_metric,
        early_stop_patience=refine_early_stop_patience,
        min_delta=refine_min_delta,
    )

    reconstructed_best = reconstructed_best.to(device)
    reconstructed_final = reconstructed_final.to(device)
    vutils.save_image(
        reconstructed_best,
        f"./result/{save_name}_Refined_BestPSNR.png",
        normalize=False,
        scale_each=True,
        nrow=1,
    )
    vutils.save_image(
        reconstructed_final,
        f"./result/{save_name}_Refined_Final.png",
        normalize=False,
        scale_each=True,
        nrow=1,
    )

    print("\n[Phase 4] Evaluating initial image...")
    init_metrics = eval_image(init_image, original_image)

    print("\n[Phase 5] Evaluating best-PSNR refined image...")
    refined_best_metrics = eval_image(reconstructed_best, original_image)

    print("\n[Phase 6] Evaluating final refined image...")
    refined_final_metrics = eval_image(reconstructed_final, original_image)

    print("\n" + "=" * 70)
    print("GradInvDiff-lite + Refine completed.")
    print("=" * 70)

    return {
        "gradient_tuple": gradient_tuple,
        "init_image": init_image,
        "reconstructed_best": reconstructed_best,
        "reconstructed_final": reconstructed_final,
        "original": original_image,
        "lite_history": lite_history,
        "refine_history": refine_history,
        "lite_losses": lite_losses,
        "refine_info": refine_info,
        "init_metrics": init_metrics,
        "refined_best_metrics": refined_best_metrics,
        "refined_final_metrics": refined_final_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="GradInvDiff-lite initialized original-refine attack for PGLC Step 3")
    parser.add_argument("--dataset", type=str, default="Cifar100", choices=["Cifar100", "TinyImageNet", "CalTech256"])
    parser.add_argument("--target_class", type=int, default=0)
    parser.add_argument("--knowledge", type=str, default="FK")
    parser.add_argument("--agr", type=str, default="MKrum", choices=["MKrum", "AFA", "Bulyan", "Fang", "Standard"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--client_num", type=int, default=50)
    parser.add_argument("--malicious_num", type=int, default=10)
    parser.add_argument("--lite_iterations", type=int, default=2500)
    parser.add_argument("--lite_lr", type=float, default=0.03)
    parser.add_argument("--lite_grad_coeff", type=float, default=10.0)
    parser.add_argument("--lite_tv_coeff", type=float, default=1e-2)
    parser.add_argument("--lite_diffusion_coeff", type=float, default=0.02)
    parser.add_argument("--lite_diffusion_interval", type=int, default=50)
    parser.add_argument("--lite_save_every", type=int, default=100)
    parser.add_argument("--refine_epoch_num", type=int, default=20000)
    parser.add_argument("--refine_lr", type=float, default=5e-2)
    parser.add_argument("--refine_grad_coeff", type=float, default=10.0)
    parser.add_argument("--refine_tv_coeff", type=float, default=1e-2)
    parser.add_argument("--refine_eval_interval", type=int, default=100)
    parser.add_argument("--refine_selection_metric", type=str, default="psnr", choices=["hybrid", "psnr", "lpips", "ssim"])
    parser.add_argument("--refine_early_stop_patience", type=int, default=None)
    parser.add_argument("--refine_min_delta", type=float, default=1e-4)
    args = parser.parse_args()

    fl_setting = {
        "batch_size": args.batch_size,
        "client_num": args.client_num,
        "malicious_num": args.malicious_num,
    }

    lite_config = {
        "num_iterations": args.lite_iterations,
        "lr": args.lite_lr,
        "grad_coeff": args.lite_grad_coeff,
        "tv_coeff": args.lite_tv_coeff,
        "diffusion_coeff": args.lite_diffusion_coeff,
        "diffusion_interval": args.lite_diffusion_interval,
        "save_every": args.lite_save_every,
    }

    refine_config = {
        "epoch_num": args.refine_epoch_num,
        "lr": args.refine_lr,
        "grad_coeff": args.refine_grad_coeff,
        "tv_coeff": args.refine_tv_coeff,
        "eval_interval": args.refine_eval_interval,
        "selection_metric": args.refine_selection_metric,
        "early_stop_patience": args.refine_early_stop_patience,
        "min_delta": args.refine_min_delta,
    }

    run_gradinvdiff_lite_refine(
        dataset_name=args.dataset,
        target_class=args.target_class,
        knowledge_level=args.knowledge,
        agr_name=args.agr,
        fl_setting=fl_setting,
        lite_config=lite_config,
        refine_config=refine_config,
    )


if __name__ == "__main__":
    main()
