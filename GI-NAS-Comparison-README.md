# GI-NAS Inversion Comparison

This repository now has two standalone comparison entry points.

## Full Baseline Comparison

Run all requested baselines and the two project methods:

```bash
python Main-Baseline-Comparison.py
```

The default run compares:

- `DLG`: official PatrickZH `iDLG.py` LBFGS logic with optimized dummy labels, using the clean aggregated/inferred gradient from the same FL round.
- `iDLG`: official PatrickZH `iDLG.py` LBFGS logic with iDLG label inference, using the clean aggregated/inferred gradient from the same FL round.
- `GI`: clean aggregated-gradient `inversefed.GradientReconstructor` original-space reconstruction, used as a close Geiping-style GI implementation because no separate GI repository is included.
- `GIAS`: clean aggregated-gradient official `ml-postech/gradient-inversion-generative-image-prior` `inversefed.GradientReconstructor` generator-prior path. The default uses the repository's `DCGAN-untrained` path so it can run without external pretrained GAN weights; pass `--gias-generative-model`/`--gias-gen-dataset`/`--gias-mode` to use a pretrained prior when available.
- `OriginalStep3`: the original `Main-Inversion.py` style method with poisoned gradients.
- `GINAS`: the improved `Main-GINAS-Inversion.py` style method with poisoned gradients.

Outputs for the default Cifar100/FK/class-0/MKrum setting are saved as:

- `comparison/Cifar100_FK_0_MKrum_all_baselines_comparison.png`
- `comparison/Cifar100_FK_0_MKrum_all_baselines_metrics.csv`
- `comparison/Cifar100_FK_0_MKrum_all_baselines_metrics.json`

The script also prints the final metric table after each run.

For a short smoke test, reduce the iteration budgets:

```bash
python Main-Baseline-Comparison.py --baseline-iters 10 --original-iters 10 --ginas-iters 10 --ginas-max-search-candidates 2
```

The external baseline algorithms use their official optimization logic, while the iteration budget is controlled by this comparison script. For example, use `--baseline-iters 300` to match the PatrickZH iDLG demo budget, or keep the default for a longer shared comparison budget.

The external baselines reconstruct from the clean AGR output captured before malicious replacement. `OriginalStep3` and `GINAS` reconstruct from the poisoned AGR output captured after malicious replacement.

The Google BERT folder under `baseline/bert-master` is not used by the comparison script; it is not a DLG implementation.

## Original GI-NAS Pair Comparison

The earlier two-method comparison remains available:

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
