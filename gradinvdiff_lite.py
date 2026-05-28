import copy
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils

import global_var


device = global_var.get_device()


def total_variation(x: torch.Tensor) -> torch.Tensor:
    diff1 = torch.norm(x[:, :, :, :-1] - x[:, :, :, 1:])
    diff2 = torch.norm(x[:, :, :-1, :] - x[:, :, 1:, :])
    return diff1 + diff2


def clip_loss(x: torch.Tensor) -> torch.Tensor:
    clipped = x.detach().clone()
    clipped.data[clipped.data < 0] = 0.0
    clipped.data[clipped.data > 1] = 1.0
    return torch.norm(x - clipped, 2)


def gaussian_blur_2d(x: torch.Tensor, kernel_size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd.")

    coords = torch.arange(kernel_size, device=x.device, dtype=x.dtype) - kernel_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d.view(1, 1, kernel_size, kernel_size)
    kernel_2d = kernel_2d.repeat(x.shape[1], 1, 1, 1)
    padding = kernel_size // 2
    return F.conv2d(x, kernel_2d, padding=padding, groups=x.shape[1])


def cosine_lr(optimizer: torch.optim.Optimizer, base_lr: float, step: int, total_steps: int) -> None:
    if total_steps <= 1:
        lr = base_lr
    else:
        lr = 0.5 * (1 + math.cos(math.pi * step / (total_steps - 1))) * base_lr
    for group in optimizer.param_groups:
        group["lr"] = lr


def gradient_tuple_to_named_dict(
    model: nn.Module,
    inference_gradient: Tuple[torch.Tensor, ...]
) -> Dict[str, torch.Tensor]:
    gradient_dict = {}
    for (name, _), grad in zip(model.named_parameters(), inference_gradient):
        if grad is not None:
            gradient_dict[name] = grad.detach().clone().to(device)
    return gradient_dict


class GradInvDiffLite:
    """
    A standalone inversion module inspired by diffusion-based gradient inversion.

    This version keeps the original PGLC pipeline untouched and implements a
    separate third-step attack for side-by-side comparison.
    """

    def __init__(
        self,
        model: nn.Module,
        image_shape: Tuple[int, int, int],
        config: Optional[Dict] = None
    ) -> None:
        self.model = copy.deepcopy(model).to(device)
        self.model.eval()
        self.image_shape = image_shape
        self.config = {
            "lr": 0.03,
            "num_iterations": 2500,
            "grad_coeff": 10.0,
            "tv_coeff": 1e-2,
            "l2_coeff": 1e-6,
            "clip_coeff": 0.1,
            "diffusion_coeff": 0.02,
            "diffusion_interval": 50,
            "diffusion_kernel": 5,
            "diffusion_sigma": 1.0,
            "projection_blend": 0.15,
            "init_mode": "noise",
            "save_every": 100,
            "seed": 0,
        }
        if config is not None:
            self.config.update(config)

    def attack(
        self,
        target_gradient: Dict[str, torch.Tensor],
        target_class: int,
        original_image: Optional[torch.Tensor] = None,
        save_name: str = "gradinvdiff_lite",
        output_dir: str = "./output",
        result_dir: str = "./result",
        logger=None,
        show_progress: bool = True,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, Dict[str, List[float]]]:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(result_dir, exist_ok=True)

        random.seed(self.config["seed"])
        torch.manual_seed(self.config["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config["seed"])

        dummy = self._initialize_image(original_image)
        dummy_label = torch.LongTensor([target_class]).to(device)
        optimizer = torch.optim.Adam([dummy], lr=self.config["lr"], betas=(0.5, 0.9), eps=1e-8)

        history: List[torch.Tensor] = []
        losses = {
            "total": [],
            "grad": [],
            "tv": [],
            "l2": [],
            "clip": [],
            "diffusion": [],
        }

        best_loss = float("inf")
        best_dummy = dummy.detach().clone()

        for step in range(self.config["num_iterations"]):
            cosine_lr(optimizer, self.config["lr"], step, self.config["num_iterations"])
            optimizer.zero_grad()
            self.model.zero_grad()

            grad_loss = self._gradient_matching_loss(dummy, dummy_label, target_gradient)
            tv_reg = total_variation(dummy)
            l2_reg = torch.norm(dummy, 2)
            clip_reg = clip_loss(dummy)
            diffusion_reg = self._diffusion_prior_loss(dummy)

            total_loss = (
                self.config["grad_coeff"] * grad_loss
                + self.config["tv_coeff"] * tv_reg
                + self.config["l2_coeff"] * l2_reg
                + self.config["clip_coeff"] * clip_reg
                + self.config["diffusion_coeff"] * diffusion_reg
            )

            total_loss.backward()
            optimizer.step()

            with torch.no_grad():
                dummy.data.clamp_(0.0, 1.0)

            if (step + 1) % self.config["diffusion_interval"] == 0:
                with torch.no_grad():
                    dummy.data = self._diffusion_projection(dummy.data)
                    dummy.data.clamp_(0.0, 1.0)

            losses["total"].append(float(total_loss.item()))
            losses["grad"].append(float(grad_loss.item()))
            losses["tv"].append(float(tv_reg.item()))
            losses["l2"].append(float(l2_reg.item()))
            losses["clip"].append(float(clip_reg.item()))
            losses["diffusion"].append(float(diffusion_reg.item()))

            if total_loss.item() < best_loss:
                best_loss = float(total_loss.item())
                best_dummy = dummy.detach().clone()

            if step % self.config["save_every"] == 0 or step == self.config["num_iterations"] - 1:
                snapshot = dummy.detach().clone().cpu()
                history.append(snapshot)
                save_path = os.path.join(output_dir, f"{save_name}_lite_iter_{step}.png")
                vutils.save_image(snapshot, save_path, normalize=False, scale_each=True, nrow=1)

            if show_progress and (step % 100 == 0 or step == self.config["num_iterations"] - 1):
                message = (
                    f"[GradInvDiff-lite] iter={step} "
                    f"total={total_loss.item():.4f} "
                    f"grad={grad_loss.item():.4f} "
                    f"diff={diffusion_reg.item():.4f}"
                )
                print(message)
                if logger is not None:
                    logger.info(message)

        final_image = best_dummy.detach()
        vutils.save_image(
            final_image,
            os.path.join(result_dir, f"{save_name}_GradInvDiffLite.png"),
            normalize=False,
            scale_each=True,
            nrow=1,
        )

        return history, final_image, losses

    def _initialize_image(self, original_image: Optional[torch.Tensor]) -> torch.Tensor:
        shape = (1, *self.image_shape)
        mode = self.config["init_mode"]

        if mode == "zeros":
            dummy = torch.zeros(shape, device=device)
        elif mode == "blur" and original_image is not None:
            dummy = gaussian_blur_2d(original_image.detach().clone().to(device), kernel_size=7, sigma=1.5)
        else:
            dummy = torch.rand(shape, device=device)

        dummy = dummy.clamp(0.0, 1.0)
        return dummy.requires_grad_(True)

    def _compute_named_gradients(
        self,
        dummy_data: torch.Tensor,
        dummy_label: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        logits = self.model(dummy_data)
        loss = nn.CrossEntropyLoss()(logits, dummy_label)
        grads = torch.autograd.grad(loss, self.model.parameters(), create_graph=True)

        named_grads = {}
        for (name, _), grad in zip(self.model.named_parameters(), grads):
            named_grads[name] = grad
        return named_grads

    def _gradient_matching_loss(
        self,
        dummy_data: torch.Tensor,
        dummy_label: torch.Tensor,
        target_gradient: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        pred_gradient = self._compute_named_gradients(dummy_data, dummy_label)
        pred_vector = []
        target_vector = []

        for name, target_grad in target_gradient.items():
            if name not in pred_gradient:
                continue
            pred_flat = pred_gradient[name].reshape(-1)
            target_flat = target_grad.reshape(-1)
            if pred_flat.numel() == 0:
                continue
            pred_vector.append(pred_flat)
            target_vector.append(target_flat)

        if not pred_vector:
            return torch.tensor(0.0, device=device)

        pred_vector = torch.cat(pred_vector)
        target_vector = torch.cat(target_vector)

        pred_norm = torch.norm(pred_vector, p=2) + 1e-12
        target_norm = torch.norm(target_vector, p=2) + 1e-12
        cosine_term = torch.sum(pred_vector * target_vector) / (pred_norm * target_norm)
        return 1 - cosine_term

    def _diffusion_prior_loss(self, dummy_data: torch.Tensor) -> torch.Tensor:
        denoised = self._diffusion_projection(dummy_data)
        return torch.norm(dummy_data - denoised, p=2)

    def _diffusion_projection(self, dummy_data: torch.Tensor) -> torch.Tensor:
        kernel_size = self.config["diffusion_kernel"]
        sigma = self.config["diffusion_sigma"]
        blend = self.config["projection_blend"]
        projected = gaussian_blur_2d(dummy_data, kernel_size=kernel_size, sigma=sigma)
        projected = blend * projected + (1 - blend) * dummy_data
        return projected.clamp(0.0, 1.0)
