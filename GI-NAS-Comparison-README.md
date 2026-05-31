# GI-NAS Inversion Comparison

This repository now has a standalone comparison entry point:

```bash
python Main-Compare-Inversion.py
```

The script keeps the original inversion implementation untouched. It simulates
one shared `gradient_tuple`, then reconstructs the same target image with:

- `OriginalStep3`: the original `gardient_inversion_attack` path.
- `GINAS`: the new GI-NAS style over-parameterized generator search path.

Both methods use the same `inference_gradient`, `previous_global_model_state_dict`,
`target_class`, and `original_image = target_img_batch[0][0:1]`.

## Outputs

For the default Cifar100/FK/class-0/MKrum setting, comparison artifacts are saved as:

- `comparison/Cifar100_FK_0_MKrum_Target.png`
- `comparison/Cifar100_FK_0_MKrum_comparison.png`
- `comparison/Cifar100_FK_0_MKrum_metrics.csv`
- `comparison/Cifar100_FK_0_MKrum_metrics.json`

The comparison image has three columns:

1. Target image
2. Original Step-3 reconstruction
3. GI-NAS reconstruction

## Metrics

The CSV and JSON files include:

- `mse`: pixel-space mean squared error.
- `psnr`: peak signal-to-noise ratio.
- `ssim`: structural similarity.
- `lpips`: perceptual distance, if LPIPS is available.
- `grad_cosine`: cosine similarity between reconstruction gradient and leaked gradient.
- `grad_cosine_loss`: the gradient matching loss, lower is better.

Both default inversion budgets are set to 20000 iterations.
