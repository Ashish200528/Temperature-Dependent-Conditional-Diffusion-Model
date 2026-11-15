# Temperature-Dependent Conditional Diffusion Model

Conditional denoising diffusion probabilistic modelling for inverse design of
temperature-dependent acoustic metasurface geometries. The input is an absorption
spectrum sampled at 201 frequencies from 80 to 180 Hz, together with an operating
temperature between 15 and 80 °C. The output comprises five bounded geometric
parameters, `[d, t, a, w, l_eff]`, in millimetres.

## Notebooks

| Notebook | Purpose | Required input |
| --- | --- | --- |
| [Temperature-Dependent-Conditional-Diffusion-Model.ipynb](Temperature-Dependent-Conditional-Diffusion-Model.ipynb) | Generate the uniform physical dataset; train, fine-tune, select checkpoints and evaluate; export recovery bundles. | None for a fresh training run. |
| [notebook9da0460fe4.ipynb](notebook9da0460fe4.ipynb) | Expanded evaluation of the existing frozen trained system across 13,414 spectrum–temperature conditions. | The supplied frozen validation inputs below, or the complete original training output. |

Both notebooks retain their original executed code and saved outputs. Their
SHA-256 checksums and the review scope are recorded in
[docs/SUBMISSION_REVIEW.md](docs/SUBMISSION_REVIEW.md).

## Run on Kaggle

### Reproduce the expanded validation using the supplied trained models

1. Download [the frozen validation input ZIP](artifacts/Standalone_D_795c7694fe3e84c7_FROZEN_VALIDATION_INPUTS.zip)
   using GitHub's **Download raw file** button. It is approximately 34.7 MiB.
2. Upload this ZIP as a Kaggle Dataset. Retain it as a ZIP, or extract it while
   preserving its internal directory structure.
3. Import `notebook9da0460fe4.ipynb` into a Kaggle notebook, enable a GPU, and attach
   that Dataset through **Add Input**. A separate training run is unnecessary.
4. Run all cells in order. Source discovery recursively examines input and working
   directories, including ZIP members, and verifies the checkpoint and
   normalization hashes before evaluation.
5. Check that the final output says **`FINAL STATUS: COMPLETE`** and
   **`committed jobs: 430 / 430`**. A report generated from an interrupted run is
   not the completed validation.
6. Download both the new `FULL_BUNDLE.zip` and `RESULTS_REPORT.zip`.

The compact input ZIP contains the two frozen inference checkpoints used by the
notebook, normalization, the original configuration and selection record, and
exact geometry–temperature keys for all 500,000 original examples. These keys
support the evaluation's duplicate-exclusion check. It is an inference input
package; it does not contain the full training spectra, every historical
checkpoint, or optimizer recovery state. Its internal `INPUT_MANIFEST.json`
records hashes for every payload file. The notebook verifies its required
checkpoint hashes independently.

The original `Standalone_D_795c7694fe3e84c7_FULL_BUNDLE.zip` and its complete
extracted output are also supported inputs. A results-only report ZIP cannot
replace the required models and exclusion keys.

### Train a new system from the beginning

Import `Temperature-Dependent-Conditional-Diffusion-Model.ipynb`, enable a GPU,
and run all cells. No input dataset or checkpoint is required. The default
configuration generates 500,000 uniformly sampled geometry–temperature examples,
uses 80% for training and 20% for held-out validation, and fits normalization on
training rows only. The scheduled budgets are 150 base-training epochs and
30 fine-tuning epochs. Fine-tuning updates the full network at a lower learning
rate. Scheduled raw and exponential-moving-average checkpoints are retained.

Checkpoint selection uses development and separate confirmation requests before
the locked evaluation. The deployed checkpoint is selected by that procedure;
it is not automatically the last training or fine-tuning epoch. The published
expanded spectral-matching results use the already selected
`D_base_s42_e045_raw` checkpoint from training run `795c7694fe3e84c7`.
The expanded validation notebook pins that original run and its exact hashes.
Re-running training creates a new experiment and does not automatically replace
the frozen models used for the published evaluation.

Keep the training notebook's `FULL_BUNDLE.zip` for exact training recovery. File
or variable persistence alone is not a substitute for that backup. Use the same
configuration and attach the saved full bundle to resume an interrupted run.

## Method

- **Condition:** the peak-normalized 201-point spectrum, its peak amplitude and
  normalized temperature form a 203-dimensional vector.
- **Denoiser:** a fully connected conditional network with four residual blocks,
  hidden width 256 and 128-dimensional spectrum and timestep embeddings;
  1,701,509 trainable parameters in total.
- **Training:** velocity prediction with a 300-step cosine diffusion schedule,
  supplemented by differentiable temperature-dependent acoustic response losses.
  Geometry uses a standardized logit representation and bounded sigmoid decoding.
- **Inference:** 300 ancestral reverse-diffusion steps generate 20 candidates per
  condition. The fixed analytical score selects the final geometry from those
  candidates. The analytical model evaluates the resulting absorption spectra.

The evaluated bounds in millimetres are:

| Parameter | Minimum | Maximum |
| --- | ---: | ---: |
| `d` | 0.5 | 10 |
| `t` | 0.1 | 2 |
| `a` | 50 | 200 |
| `w` | 5 | 50 |
| `l_eff` | 100 | 1500 |

## Expanded validation results

The primary results below use the frozen spectral-matching route
`shape_frozen` with a candidate budget of 20. The model and selection rule
remain fixed throughout evaluation.

| Target family | Conditions | Mean overlap | Median overlap | Mean RMSE |
| --- | ---: | ---: | ---: | ---: |
| 6 Hz Lorentzian | 1,414 | 96.81% | 97.41% | 0.01132 |
| Ordinary physical | 6,000 | 94.96% | 97.32% | 0.00822 |
| High-absorption physical | 6,000 | 96.46% | 97.56% | 0.01936 |

Lorentzian targets have unit height and 6 Hz full width at half maximum. The grid
contains 101 peak centres (80–180 Hz in 1 Hz increments) and 14 temperatures
(15–80 °C in 5 °C increments). Mean absorption at the requested centre frequency
is 98.31%, and mean in-band peak-frequency error is 0.151 Hz.

Each physical family contains three independently generated 2,000-condition
banks, using data seeds 42, 1337 and 2024. These are different evaluation banks,
not separately trained networks. Ordinary targets retain all response qualities
from uniformly sampled geometries and temperatures; high-absorption targets
condition that physical sampling on a sampled peak absorption of at least 0.99.
The training data remain uniformly sampled without this quality filter.

Overlap is `1 - sum(abs(achieved - target)) / sum(achieved + target)` on the
201-point comparison grid. RMSE uses absorption coefficients on the 0–1 scale.
Peak and achieved-bandwidth checks use a separate 0.1 Hz grid within 80–180 Hz.
Both half-height crossings must lie within the band to measure target FWHM.
These results describe analytical-model validation of the specified frequency,
temperature and target scope.

The exact selected results for every one of the 13,414 primary conditions are in
[results/final_validation_primary.csv](results/final_validation_primary.csv).
[results/final_validation_summary.csv](results/final_validation_summary.csv)
contains the unrounded aggregates. The original completion, bank checks,
effective protocol and checkpoint selection records are also retained in
`results/`. Additional routes and candidate budgets remain available in the
executed validation notebook and in newly generated full output bundles.

## Dependencies and software checks

Kaggle normally provides the required packages. For a local Python environment:

```bash
python -m pip install -r requirements.txt
python tools/check_submission.py
```

For the small CPU integration checks of both notebooks, including reduced
training/fine-tuning and full-size frozen-model inference:

```bash
python tools/check_submission.py --smoke
```

These smoke checks use reduced data and case counts and do not reproduce or
replace the complete research evaluation. Full validation requires a GPU by
default. The saved evaluation records Python 3.13.16, NumPy 2.1.3, PyTorch
2.11.0+cu130 and a Tesla T4. The review environment is recorded separately in
[results/review_environment.json](results/review_environment.json). Matching
software, hardware, chunk sizes and seeds matters for floating-point
reproducibility; a fresh run on another environment may differ slightly.

## License

The original project code, notebook documentation, supplied project-generated
model weights and generated numerical artifacts are available under the
[MIT License](LICENSE), SPDX identifier `MIT`. See
[LICENSE_SCOPE.md](LICENSE_SCOPE.md) for the files covered. Retain the copyright
and permission notice when redistributing copies or substantial portions.
Third-party dependencies retain their own licenses. The associated paper's
publication license is determined separately by its publisher.

If you use this work in research, please cite the associated publication.
