# Submission code and artifact review

Review date: 16 November 2026.

The submitted executed notebooks were checked without changing their scientific
source code, frozen selections or recorded outputs. No blocking execution or
artifact issue was found in the checks below. This is a software and recorded
result review, not a new complete GPU training experiment or a certification of
conference acceptance.

## Preserved notebooks

| File | SHA-256 | Executable cells |
| --- | --- | ---: |
| `Temperature-Dependent-Conditional-Diffusion-Model.ipynb` | `a365b23e20e6ae423eaa3ec84c92bf3023e177535ff6d11812f148d0c622a6b7` | 8 |
| `notebook9da0460fe4.ipynb` | `7af1aacf963561f56b2482eac45878e5ed87e07208a8c8b297d42d0169e4130f` | 8 |

Both notebooks pass Jupyter notebook schema validation and Python syntax checks.
Their visible scientific code agrees with the source embedded for provenance
capture. Neither contains a saved error output. All 24 shared scientific
functions/classes are identical between the training and validation notebooks,
including the acoustic equations, denoiser, bounded decoder, condition encoder,
300-step sampler and scoring functions.

The training notebook's saved outputs record all 150 base epochs and 30
fine-tuning epochs. Its `research_protocol.executed` metadata is inherited from
the authored template and reads `false`; it is not used as execution evidence.
The actual execution counts and saved run outputs record the completed run.
The original file is preserved rather than rewriting that historical metadata.

## Original completed validation

- Parent training run: `795c7694fe3e84c7`.
- Expanded validation run: `afd83168772240f2`.
- Original saved status: `COMPLETE`, with **430 / 430** committed jobs.
- Verified every one of **1,802** manifest-listed files in the supplied original
  validation `FULL_BUNDLE`, including each file's SHA-256 and byte count.
- The primary results use `shape_frozen`, budget 20, checkpoint
  `D_base_s42_e045_raw` and one trained model seed, 42.
- The primary CSV contains 13,414 distinct requests: 1,414 Lorentzian, 6,000
  ordinary physical and 6,000 high-absorption physical targets. All selected
  geometries are usable and satisfy the five numerical parameter bounds.
- Recomputed family aggregates from those exact per-condition rows. They match
  the reported overlap/RMSE values in the README.
- The original bank-check record confirms 500,000 original cases checked,
  12,000 distinct new physical cases and no exact original-case duplicates.
- The 6 Hz Lorentzian grid contains 101 frequency centres and 14 temperatures.
  Target FWHM is measurable for 1,330 cells; 84 edge cells remain unassessed for
  width while contributing to other applicable metrics.

The validation notebook evaluates existing models and does not perform training
or fine-tuning. The full training schedule must not be interpreted as a claim
that the final reported model is the last fine-tuning checkpoint. Its frozen
selection record identifies the checkpoint actually used.

## Fresh software checks

Run with:

```bash
python tools/check_submission.py --smoke
```

All checks passed in the environment recorded in
`results/review_environment.json`:

1. Reduced training and full-network fine-tuning run end to end, with the
   notebook's official smoke controls. Four training export archive types pass
   their verification checks.
2. The newly supplied compact frozen-input ZIP is successfully discovered and
   validated by the actual validation notebook.
3. Reduced-case validation runs end to end using the original 1,701,509-parameter
   frozen models and 300 reverse-diffusion steps. All 120 route/budget output rows
   have usable selected geometries.
4. An additional inference check runs 20 candidates for each of two conditions
   with the full-size frozen spectral-matching model and verifies their bounds.
5. Validation `FULL_BUNDLE` and `RESULTS_REPORT` archives pass verification.
6. Re-running from the verified validation archive reaches `COMPLETE` without
   regenerating a committed inference job.

These are CPU software checks with reduced datasets/case counts. They are not
new research accuracy measurements. The complete 150/30-epoch GPU training and
13,414-condition GPU inference were not repeated during this review; the full
results refer to the supplied completed run and its verified artifacts.

## Reproduction and distribution additions

The repository previously contained only the training notebook and introductory
documentation. This update adds the executed expanded validation notebook, the
compact frozen validation inputs, unfiltered primary per-condition results,
unrounded aggregates, provenance records, dependency instructions and a reusable
check script.

The frozen input package is about 34.7 MiB. It contains the two required frozen
checkpoints, normalization, parent configuration and selection record, original
case-exclusion keys and their receipt, an internal hash manifest and the MIT
license. It supports inference and exact-case novelty checking. The complete
training dataset, optimizer state and every historical checkpoint remain in
the separate original training `FULL_BUNDLE`.

The standard root MIT license remains unchanged. `LICENSE_SCOPE.md` clarifies
its application to the added original code, documentation, project-generated
checkpoints and numerical artifacts. Third-party dependencies and the paper's
publication license retain their separate licensing arrangements.
