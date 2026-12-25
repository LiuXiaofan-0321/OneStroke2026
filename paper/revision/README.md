# Reproducing the revised OneStroke study

The original manuscript is preserved in [the September submission](../releases/2026-09-17-submission/). The active roots are [manuscript.tex](../manuscript.tex) and [ESM_1.tex](../ESM_1.tex). The [design](DESIGN.md) separates the archived comparison from new analyses. For independent ratings see [the study lead's instructions](RATERS_zh.md). Original individual returns and any new responses stay off Git.

All shell commands below start from the repository root. Use a Python 3.12 environment. The primary experiment files are in [the revision results](../../artifacts/paper_ijdar/revision/). The code treats the old field called “parsed ASDS” as the union of recorded masks.

## Quick checks without raw images or weights

```bash
python -m pip install -e ".[paper]"
python -m onestroke_model.revision.verify
python -m onestroke_model.revision.refit
python paper/tools/revision_tables.py --check
python paper/figures/revision/build_scalar_effects.py
```

The verification command checks the original test metrics and calibration metadata, denominators, pairing, held-out identities, pooled pixel ratios, scalar correlations and location estimates. The refit command repeats the full 861-way weight search inside each of 10,000 character bootstrap draws. The tests compare its rank calculation with literal row expansion. Neither command needs an Internet connection after installation.

```bash
(cd paper && latexmk -pdf -file-line-error -halt-on-error -interaction=nonstopmode manuscript.tex ESM_1.tex)
python paper/tools/check_paper.py
python paper/tools/build_submission_zip.py --output paper/deliverables/manuscript-source.zip
python paper/tools/build_submission_zip.py --with-esm --output paper/deliverables/online-editor.zip
```

The manuscript archive has one root, a generated bibliography and only the referenced figures and fragments. The ESM is uploaded separately. The online editor archive contains both roots. The original submitted snapshot and the study forms are not bundled into the manuscript. The older `build_online_package.py` collects a larger historical working tree and is unnecessary for the current release. [Author checks](AUTHOR_CHECKLIST.md) include permissions, consent, source release and report handling.

## Evidence files

| Files under the revision results directory | Unit and use |
|---|---|
| `calibration.json`, `tile_sensitivity.json`, `tile_pixels.csv`, `tile_pairs.csv` | Validation grid audit and sensitivity to reconstructing masks from coloured stroke exports |
| `restoration.json`, `source_tiles.*` | Archive and split replay, stroke-level colour rules, component counts and correspondence with saved masks |
| `score_range.json`, `withholding.json` | Within-character score strata and held-out placement threshold controls |
| `within_character_screen.csv`, `near_duplicates.json` | All 7,070 distinct within-identity comparisons, including raw areas, intersection and a possible rendering-group link |
| `group_sensitivity*.json`, `character_counts_grouped.csv`, `crossfit_grouped.json`, `heldout_between_groups.json` | Sensitivity to grouping strongly nested renderings within the same identity |
| `audit.json`, `sampling.json` | Archived runs, cohort reuse, sampling frame and overlap prevalence |
| `development_ablations.csv`, `development.json`, `refit.json` | One row per rated pair, fixed-score analyses and refitted intervals |
| `original_panel.json` | Aggregate agreement, author involvement, weighting and ordinal sensitivity on the three original returns |
| `visual_features.*` | Fixed generic visual features on the same pairs |
| `crossfit_training.json`, `character_counts.csv`, `crossfit_segmentation.json` | One training record per fit and sufficient pixel counts by character, seed and head |
| `budget_*.json`, `budget_counts.csv` | Same number of updates with one or four distinct examples per training character |
| `heldout_allocations.*` | Natural-pair allocation by variant and seed on characters outside training |
| `allocation_resolution.*` | Pixel and signed-cell comparisons with identical pair weights, conditional one-label bounds and assignment multiplicities |
| `historical_galleries.*` | HCSU identity matrices, rankings and paired differences by disjoint calligrapher group |
| `context_*.csv`, `context_*.json` | Orientation and supervised neighbourhood estimates on the same deletion cases |
| `crossfit_pairs.csv`, `crossfit_scores.json` | Unseen-character predictions scored on the original rated pairs |
| `mask_observations.csv.gz` | 8,400 attempts keyed by reference, intervention and level, with blank fields for ineligible measures |
| `alignment_*.csv`, `controlled_by_edit.csv`, `historical.json`, `diagnostics.json`, `failure_categories.csv`, `registration.json`, `postfit.json`, `extent.json` | Repeated comparisons on the 200 cached references |
| `external_heads.json`, `external_head_counts.csv.gz` | Paired 160-pixel transfer on 729 handwritten and 433 complete non-project typeface records. Keep all 15 fits in each image resample. |
| `errors_*.json` | Disjoint pixel error categories, paired family errors and the exploratory assigned-majority screen |
| `external_audit.json`, `pixels_*.csv`, `removal_*.csv`, `transfer_*.json` | Per-image counts and controlled deletion results. Suffixes project, w and k refer to the project test, CCSE-HW and CCSE-Kai. |
| `natural_allocations.csv`, `natural.json`, `stress.csv`, `stress.json` | All natural standard-test pairs, and an exploratory off-grid test with matched no-deletion controls |

A difference key `a - b` always subtracts the second value from the first. The old alignment comparison uses the separately labelled benefit direction. `overlap` in the pixel tables means membership in two or more direction families. `exact_overlap` counts full family-set equality on these pixels. Empty values for the endpoint ablation denote an unavailable output. In the deletion tables `standard` uses centroid registration and `extra` adds the translation candidate. `svm`, `ungated`, `duplicated` and `attributed` are indicators for family correctness, not the predicted class ID. `primary` in the natural test refers to the dominant family. Unassigned mass is counted separately from the five families. All public tables omit raw raster and individual evaluator data.

## Full rerun

The 690-group check is post hoc, based on an image-only screen. It does not change the original 769-image splits or prove writer identities. The full panel includes six pairs whose images belong to the same group. To form the 117-pair subset, the analysis takes a maximum matching within each character, excluding self-links and breaking ties in pair-ID order. Declared group counts never stand for confirmed writing events.

The working environment used CPU PyTorch 2.9.1, torchvision 0.24.1, Transformers 4.57.3, NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0, scikit-image 0.26.0, scikit-learn 1.8.0 pycocotools 2.0.11, pyzipper 0.4.0, OpenCV 5.1.0 and Matplotlib 3.11.2. Training can take many hours. Use a fresh checkout for independent reproduction. Intermediate files go to the ignored `artifacts/revision_work/` directory. Keep separate work directories for different input versions. Existing checkpoints and prediction caches support resuming the same experiment.

```bash
python -m pip install -e ".[paper,revision,train,serve,dev]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
mkdir -p incoming
```

### Data sources

Use authorized copies under `incoming/`. Check all archive and checkpoint hashes before processing. Do not commit the data. The [recovery report](../../DATA_RECOVERY_REPORT.md) describes the acquisition archive under its former repository name. The original commit is [7cffa3f](https://github.com/ChloeWeever/OneStroke/tree/7cffa3fbb29c5cbea8c9f7f3e485614b9ba77e49). The archive named `OneStroke-main.tar.gz` must have digest `b9924007099033cc8b62128dc2139ea9cb04a66a48e56c46518407677254450d` and the original `OneStroke-main` prefix. A newly generated archive by commit can have a different prefix. Use the original bytes or an already verified restoration.

```bash
python -m onestroke_model.scripts.restore_legacy_gt --archive incoming/OneStroke-main.tar.gz
tar -xOf incoming/OneStroke-main.tar.gz OneStroke-main/StrokeSegmentation/data/asset/stroke_vector_mapping.py > incoming/stroke_vector_mapping.py
python -m onestroke_model.scripts.build_dataset_qc --output-dir artifacts/revision_qc
python -m onestroke_model.revision.audit
python -m onestroke_model.revision.source_tiles --mapping incoming/stroke_vector_mapping.py
```

The archive has a single time-suffixed stroke image in training glyph 3/11. Its 3,559 foreground pixels all fall in the assigned family. One duplicated JPEG pair, 37/10 and 37/11, has different decoded grayscale digests across the historical and present environments. The verified archive bytes, every mask digest, all QC decisions and both split memberships agree. Neither JPEG belongs to the 150-pair study.

The [May stroke export](https://github.com/ChloeWeever/OneStroke/tree/4245cb3caf2beac9e634492326a29d1e3dd447ee/StrokeSegmentation/data/output_img/0/0) predates the [first commit of this collector](https://github.com/ChloeWeever/OneStroke/commit/65f986a4b8ec74e22adfa309297d2548f195f8cb). The latter documents a possible automatic marker source, without establishing the history of every earlier sample. The colour replay uses the recovered JPEGs. The [historical mapping code](https://github.com/ChloeWeever/OneStroke/blob/7cffa3fbb29c5cbea8c9f7f3e485614b9ba77e49/StrokeSegmentation/data/tools/tool.py) documents the RGB and HSV rules. See `source_tiles.json` and `tile_sensitivity.json` for exact matches and sensitivity to discrepancies.

* The two test archives are supplied by [Liu et al., CCSE](https://github.com/lizhaoliu-Lec/CCSE). The expected filenames and SHA-256 digests are defined in [transfer.py](../../src/onestroke_model/revision/transfer.py). No CCSE training or validation images are used.
* The 200 derived reference stacks are already in Git. See the [Calli-Tongji attribution and noncommercial terms](../../references/cache/segformer_b2_v1/README.md). Never use these masks as segmentation labels.
* The frozen delivery model is the Git LFS file `checkpoints/segformer_b2_v1/best.pt` with SHA-256 `64df27aafc0eeecc07c0ac52c6ff00eef6b290ae7baf964cd5cf786262f395ce`. If a clone contains only the pointer, fetch the LFS object or download the actual file from the public repository. The 18 original QC training checkpoints are separate, and their archived per-seed evaluations and thresholds are what the original table uses.
* For the frozen visual baseline obtain `config.json` and `model.safetensors` from [the pinned DINOv2-small snapshot](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) in `incoming/dinov2-small/`. The script loads the snapshot locally without a network request.

* For the historical gallery, obtain [HCSU v1.1 by Yao, Liu and Ye](https://huggingface.co/datasets/Tongji209/HCSU/tree/77b5185a2b1405beea27ba1bc424b06787241bd8) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Place `README.md`, `DATA_LICENSE`, `bei.zip`, `tie.zip` and the two `*_annotations.json` files in `incoming/hcsu` without changing line endings. The provider gives opening instructions for these two archives in its public README. The analysis uses grayscale resizing and white padding, extracts identity comparisons and releases only scores keyed by group and position. Retain attribution and the research-use licence. The restricted Wild data are not used. For the paper see [ECCV 2026](https://doi.org/10.1007/978-3-032-37461-5_5).

### Reference experiments

```bash
python -m onestroke_model.scripts.run_cross_reference_benchmark --require-cache
python -m onestroke_model.scripts.run_controlled_perturbation_benchmark --output-dir artifacts/paper_ijdar/controlled_perturbation
python -m onestroke_model.scripts.run_alignment_ablation
python -m onestroke_model.scripts.run_feedback_diagnostic_benchmark
python -m onestroke_model.scripts.run_structure_score_audit --cache-index references/cache/segformer_b2_v1/index.json --output-dir artifacts/paper_ijdar/structure_score_audit
python -m onestroke_model.scripts.build_journal_statistics --bootstrap-iterations 5000
python -m onestroke_model.revision.historical
python -m onestroke_model.revision.diagnostic
python -m onestroke_model.revision.registration
python -m onestroke_model.revision.extent
python -m onestroke_model.revision.units
```

The field `raster_loss` concerns generation of the input transform, while the `*_crop` flags concern the selected reference warp. The last command produces both the fitted-warp sensitivity and the compressed ledger. The new translation proposal and the fine wide grid are isolated experiments. They do not change the deployed service, the old scoring rule or the ASDS weights.

### Character-held-out predictions and blinded study

```bash
python -m onestroke_model.revision.study --package
python -m onestroke_model.revision.study --package --legacy-v2
python -m onestroke_model.revision.scalar
python -m onestroke_model.revision.visual_features --model incoming/dinov2-small
python -m onestroke_model.revision.crossfit --prepare
python -m onestroke_model.revision.crossfit
python -m onestroke_model.revision.crossfit_eval
python -m onestroke_model.revision.budget
python paper/tools/package_coordinator.py
python paper/tools/package_coordinator.py --legacy-v2 --out artifacts/revision_work/legacy-analysis.zip
```

Run `--prepare` once. Five separate workers with `--folds 0` through `--folds 4` can replace the sequential training command. All use the same per-seed schedule. The summary checks that no character occurs on both sides of a fold. The optional early `crossfit_eval --only overlap` followed by `--only human` is available when all 15 overlapping fits are complete. Run `crossfit_eval --only segmentation` after the remaining variants finish. For staged evaluation during training, `--only ready` prepares pending predictions from finished checkpoints only and produces no study summaries. The full `--only segmentation --reuse` can then recheck the input, checkpoint, prediction shape, IDs and decoding invariants and recount from those predictions, inferring any remaining folds. Omit `--reuse` for a clean evaluation. Its 690-group table is a sensitivity check on the evaluation records. `heldout_allocation` needs all four sets of trained weights and uses the predictions written by this command. The two smaller annotation budgets use a separate working directory and can be run after `--prepare`. Each epoch contains the same four positions per training character. For the one-instance condition they are independently augmented repetitions.

R07–R09 (v3) are the current forms. R04–R06 (v2) are only for studies that already started. The analysis rejects mixing versions. Build both keys for exact reproduction of the archived study designs. See the design amendment for the rendering-group screen. Generating the study package never supplies consent, authorization or human observations. Only after receiving voluntary independent returns run `python -m onestroke_model.revision.returns incoming/R07_results_*.json incoming/R08_results_*.json` with one file per respondent. The independent panel and the original returns have separate protocols. For the repeated development block, the supplementary change in correlation subtracts the three-person panel correlation from that with independent readers, resampling the same characters. Block C reports reader-pair agreement conditional on at least one mark and counts separately the pairs for which neither reader marked a cell.

### Original 150-pair panel

The study lead supplied the three archived files and identified the two authors and the collaborator. All 495 keyed judgments and 150 archived means were checked. The released `original_panel.json` contains only aggregates. Its pooled sums and public means suffice to reproduce the two ICC point estimates. Agreement intervals, per-reader analyses and two-author training require authorized access to the original files. The existing collaborator cannot count as a new independent rater.

After cross-fitting, the study lead can run `python -m onestroke_model.revision.panel_audit --non-author "$NON_AUTHOR" "$PRIVATE"/E0*.csv` with the three original, byte-preserved returns. Use the confirmed code for `NON_AUTHOR`. The command matches all three published SHA-256 values and checks characters, IDs, consent flags, ratings, archived means and the original rounded agreement estimates. It computes new conditional intervals, direct-ink contrasts, a disjoint subset, median and within-character controls, and the author-only refit described in [the design](DESIGN.md). Only pooled results by role are written. Raw judgments, free text, profiles, keys and links from codes to roles are excluded from this aggregate.

The optional `legacy_returns` command takes the three original CSVs or complete original JSON backups, or one merged CSV, and a required `--non-author` code confirmed by the study lead. It checks all 495 responses and all 150 stored means, and never imputes individual ratings. If needed supply `--key` with the original internal presentation table.

### Image transfer, controlled deletions and natural allocations

```bash
python -m onestroke_model.revision.external_audit --archives incoming
python -m onestroke_model.revision.transfer --archives incoming --mapping incoming/stroke_vector_mapping.py
python -m onestroke_model.revision.removal --archives incoming --mapping incoming/stroke_vector_mapping.py
python -m onestroke_model.revision.natural --mapping incoming/stroke_vector_mapping.py
python -m onestroke_model.revision.resolution_eval --mapping incoming/stroke_vector_mapping.py
python -m onestroke_model.revision.tile_sensitivity --mapping incoming/stroke_vector_mapping.py
python -m onestroke_model.revision.stress --archives incoming --mapping incoming/stroke_vector_mapping.py
python -m onestroke_model.revision.withholding
python -m onestroke_model.revision.context_controls --archives incoming --mapping incoming/stroke_vector_mapping.py
python -m onestroke_model.revision.transfer_errors
python -m onestroke_model.revision.external_heads --archives incoming
python -m onestroke_model.revision.historical_galleries --hcsu incoming/hcsu
python -m onestroke_model.revision.heldout_allocation
python -m onestroke_model.revision.group_sensitivity
python -m onestroke_model.revision.group_sensitivity --predicted
python paper/figures/revision/build_nesting.py
python paper/figures/revision/build_acquisition.py
python paper/figures/revision/build_attribution.py --mapping incoming/stroke_vector_mapping.py
python paper/figures/revision/build_failures.py --archives incoming --mapping incoming/stroke_vector_mapping.py
python -m onestroke_model.revision.verify
python paper/tools/revision_tables.py
```

The code validates each incoming checkpoint, test archive and assignment mapping. Images and caches are not required to inspect the published counts or rebuild the tables. The artwork in the original September release remains frozen.


The auxiliary head comparison needs the 15 overlap and 15 exclusive fits. The four stages can be run individually with `--only prepare`, `--only overlap`, `--only exclusive` and `--only report`. The comparison retains each test image across all fits and uses a separate 160-pixel evaluation. The transfer error tables use only the pixel counts and paired deletion outputs. The natural test needs the saved B2 predictions. The held-out allocation check needs that test and all auxiliary predictions. HCSU comparisons use the manuscript image as query and compare it to all rubbing images within a dyad. The query and gallery positions start at zero. Equal positions denote the same character. The stored grid IDs for the private reader study are one-based. Figure provenance uses zero-based cells.

Use `python -m onestroke_model.revision.verify --only basic features` for selected checks. `python paper/tools/revision_tables.py --part development visual` rebuilds the scalar and frozen-feature tables. Rerun the full commands for the complete paper. Do not report results from any synthetic test fixtures or interrupted runs.


## Optional private weight archives

After evaluation, `python paper/tools/package_auxiliary_models.py --out artifacts/revision_work/weights` verifies each trained checkpoint against the saved training metadata and writes one ZIP per seed. The three ZIPs restore 60 primary and 30 budget fits under `artifacts/revision_work/crossfit/` when extracted at the repository root. Use a fresh work area. Prepare the source inputs independently. Check `models.json` and the per-seed checksum files. These private author archives contain weights and training logs only. No raw images, other model weights, study keys or ratings are included.
