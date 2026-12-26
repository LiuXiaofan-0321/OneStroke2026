# Follow-up on cross-domain parsing and structural similarity

[Three-page results note](TransferScoring.pdf) · [Source](TransferScoring.tex) ·
[Tables and estimates](../../artifacts/paper_ijdar/revision/) · [中文交接](HANDOFF_zh.md)

**The combined decision improves attribution on both external tests.**
On CCSE-HW it corrects 49 of the original SVM's errors and introduces 19.
On CCSE-Kai it corrects 60 and introduces 18. The fixed residual is the
same for every method. Attribution gains here cannot be attributed to
improvements in alignment.

| Cases | Released B2 | Original shape SVM | New shape alone | Multi-view parser alone | Combined | Combined minus SVM, points [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Project, 120 edits | 119 | 113 | 113 | 119 | 118 | +4.17 [0.83, 7.50] |
| HW, 728 edits | 522 | 601 | 604 | 586 | **631** | **+4.12 [1.92, 6.46]** |
| Kai, 936 edits | 826 | 815 | 816 | 834 | **857** | **+4.49 [2.67, 6.30]** |
| Kai without empty records, 438 edits | 383 | 382 | 380 | 385 | 392 | +2.28 [−0.23, 4.79] |

Against the identical improved shape component, parser evidence adds
3.71 percentage points [1.65, 5.91] on HW and 4.38 [2.67, 6.09] on Kai.
The combined method loses one correct answer against B2 on the project test.
The complete-annotation subset is nested in the full Kai test.

**On HW the improved masks recover more family information.** Mean family
Dice increases from 0.4930 to 0.6602, a gain of 0.1673 [0.1593, 0.1755]
or 0.0697 [0.0622, 0.0774] over the earlier completion rule. Exact
family recovery at crossings rises from 0.0837 to 0.2010. The corresponding
Dice gain on all Kai images is 0.0050 [0.0041, 0.0059] and the project
change is −0.0118 [−0.0124, −0.0112].

**Placement and local agreement have different effects on the two panels.**
The original and second panels rated the same 150 pairs. Correlations
below are Spearman coefficients. The table uses each score unchanged for both panels.

| Input or method | Original panel | Second panel |
|---|---:|---:|
| Original direct ink | 0.556 | 0.452 |
| Original score on held-out overlapping unions | 0.504 | 0.461 |
| Centred geometry and layout | 0.594 | 0.447 |
| Placement and layout | 0.628 | 0.475 |
| Placement with local agreement, ink only | 0.576 | 0.517 |
| Placement with local agreement, overlapping | **0.561** | **0.554** |
| Same calculation, one-label projection | 0.562 | 0.555 |
| Same calculation, trained exclusive | 0.572 | 0.566 |

For the overlapping combination, the second-panel difference versus the
original direct-ink score is +0.102 [0.019, 0.192]. Re-estimating all
percentiles inside the paired bootstrap gives [0.016, 0.189]. Counting
the two identical 165-answer vectors once gives +0.101 [0.019, 0.192].
Restricting the comparison to 117 pairs with distinct rendering groups gives
+0.095 [−0.018, 0.222]. Relative to the matched ink-only formula the
difference is +0.037 [−0.002, 0.075]. The one-label alternatives perform
similarly. The evidence for a separate contribution from the parser is
strongest on the controlled deletion task.

The scores describe agreement with ratings already received. The two
response files with identical keyed answers are retained and disclosed
in the [panel analysis](RTX5080.md#re-rating-the-150-development-pairs).
No new ratings were generated. All intervals are pointwise and exploratory.

## Decisions before the new comparisons

This exploratory follow-up uses the same cohorts as [the CUDA report](RTX5080.md).
We knew the original transfer and rating results when developing these measures.
It is not a new test set or a preregistration. The original models, scores and
labels remain fixed. We neither train on CCSE nor adjust a decision threshold
on CCSE labels. We retain all cases and comparators, including losses.

### Frozen B2 and the ink classifier

In the earlier run, family Dice on CCSE-HW benefited from completing ink but
the dominant family on a deletion often became less accurate. Inspection of
the input images alone showed low contrast and a large difference in framing.
The primary parsing comparison is multi-view B2 against the frozen 512-pixel
B2. Process each raster separately without knowing its domain. Compare views
using contrast normalization, glyph size normalization or both. Average the
family evidence in the original frame. Use the foreground and the predicted
family evidence together. Keep a separate result for the input-only control
with unchanged validation thresholds. Use five-family macro Dice, single
and multiple family agreement, and per-family Dice. The registered change,
test annotation mapping, original baselines and deletion selection are fixed.

For deletions, compare the multi-view parser, the archived shape SVM, an
augmented shape classifier from the same project training features and their
fusion. The primary fusion uses the geometric mean of parser and shape
probabilities. The shape distribution averages a source-calibrated SVM
and a tree ensemble. Report accuracy against both the released B2 and the
original SVM, with the stronger shape-only control shown separately. Report
the project test, all HW, all Kai and Kai with no empty annotations.
Intervals resample project characters or external images with methods paired.

### Structural similarity

The second panel is evaluation-only. No new rating enters fitting or
selection. Compare the two unsupervised methods on all 150 pairs.

* Geometry combines projected quantiles, soft spatial histograms and
  skeleton proximity. A variant adds size, placement and width.
* Family layout combines a width-adjusted ink distribution and common
  direction-family displacement from the held-out parser. Its direct
  ink control removes the family information.

For a combined score, average the percentile ranks of the archived direct
ink score, normalized geometry and overlapping family layout. Report an
ink-only counterpart. Use the same character folds for any estimated
quantities. As a separate development exercise, use only the old panel on
training characters for a regularized combination of geometry, layout and
existing shape features. Evaluate out-of-fold predictions on both panels.
Retain the comparisons to both direct ink and predicted union, the 117-pair
rendering sensitivity, within-character ordering and a check giving equal
weight to distinct answer vectors. Keep the two panels separate.

Report paired 95% percentile intervals with 10,000 resamples at the units
above. Score intervals condition on the computed predictions. They do not
estimate uncertainty in all conceivable model fits or in reader recruitment.

### Development decisions

Before computing correlations with the second panel, the original-panel
analysis suggested retaining placement information. We therefore also
report a canvas-preserving combination of the unaligned direct score, the
geometry score with the frame term, and the family layout score. It gave
the largest original-panel correlation among the combinations studied
here (0.628). This motivates the focus on that candidate for transfer to
the second panel. The selection makes its original-panel result exploratory.
Each percentile is calculated against other characters in the training folds.
The corresponding ink-only control, the initial combination and all
component results remain in the report.

### Follow-up after the two-panel comparison

Within-character concordance was considerably stronger than ranking across
the full panel. Two additional diagnostics, decided after seeing those
summaries, probe different causes. They use no human responses to set
parameters. Report these separately, including all controls.

1. Under an extra gallery requirement, transform the geometry, layout and
   unaligned direct similarities into percentile ranks among all pairs of
   other examples of the same character. Remove every judged glyph and
   its rendering group first. Compare the gallery alone and a fixed 50:50
   blend with the cross-character percentile score. This requires known
   identity and additional same-character examples.
2. The second reader panel showed stronger associations for some area
   agreement measures than for displacement alone. Measure how much
   stroke evidence coincides after direct-ink registration, allowing
   spatial tolerances of zero, one and three typical stroke radii.
   Use a matched ink-only control and equal weighting with the
   placement-aware score. This post hoc check is descriptive.

## Implementation notes

**Frozen transfer.** Every 512-pixel input is processed independently in
evaluation mode on CUDA. The input controls use Otsu binarization and
thresholding below 240, each in its original position and centred at a
326-pixel long side. This matches the median project training extent of
102 pixels on a 160-pixel raster at half intensity. Restore probability
maps to the original grid. With `a` equal to the median grey level
on ink divided by 128 and capped at one, use
`(1 - a) * original + a * mean(four normalized views)`.
Apply the unchanged five release thresholds, then the prior ink completion rule
for the final masks. The original masks and the input-only ablations remain
in the results. CCSE annotations supply the segmentation reference and
define the fixed interventions. Each decision aggregates the soft evidence
on each changed pixel from the side on which ink is present.

**Residual shape.** Fit only on the 3,535 project supports from 530
training glyphs. Calibrate the archived classifier by sigmoid fitting on
five held-out character folds within that training set. Average it with a
512-tree ExtraTrees model using HOG, principal directions, aspect ratio,
fill and normalized second moments. The combined decision chooses the
highest product of the shape and parser supports. After the main result,
we reran B2 to isolate the extra views. Using the original soft evidence
with the same shape component gives 610/728 on HW. Otsu alone gives
631/728 on HW and 860/936 on Kai. This simpler ablation ties the
multi-view count on handwriting and merits prospective evaluation.

**Structural score.** For a bounded similarity index multiply
`mass_blend` by 100. This is a percentile-based ranking score, not a
five-point grade. First average training-fold percentiles for the unaligned
ink score, shape with placement and family layout. Shape combines 16
directional projections, four soft grids, skeleton proximity and a frame
term for scale, position and width. Family layout compares projected
distances between matching families using the three character-held-out
predictions. Split darkness across their active families, retaining
unassigned mass. For registered agreement, apply the archived direct-ink
warp and compute normalized soft overlap at Gaussian widths 0, 3 and 9
on the 160-pixel canvas. The mean of the three overlaps becomes a
training-fold percentile. Average this percentile with the placement
index. For the matched control collapse the family maps to ink and use
ink layout. Keep the same folds and the same three seeds.

The centred score, the two monotone ridge controls and the same-character
gallery checks are all retained. The gallery requires 429 extra glyphs
across 40 characters, after exclusion of the entire rated rendering
groups. Its 2,197 calibration pairs share images. They are not additional
human observations. The ridge controls use only old-panel responses on
training characters. The placement and local-agreement formulas use no
human responses at inference.

## Reproduce

From the repository root, the [revision environment](README.md) with
NumPy, SciPy and Pillow is sufficient for these public checks. The second
panel's associations require authorized access to the private forms.

```bash
python -m onestroke_model.revision.transfer_followup --check
python -m onestroke_model.revision.structure_followup --check
python paper/tools/build_transfer_report.py --check
cd paper/revision
latexmk -pdf -halt-on-error -interaction=nonstopmode TransferScoring.tex
```

For a full replay use the original local bundle, all 75 saved CUDA prediction
banks and the released B2. With the revision dependencies including OpenCV
installed, point `PYTHONPATH` at the updated checkout's `src` and run these
commands from the **bundle root**. Use an empty private working directory
for the intermediate files. This code never changes an earlier fit.

```bash
python -m onestroke_model.revision.shape_fusion --jobs 2 --output work/shape
python -m onestroke_model.revision.normalized_transfer --archives incoming --mapping incoming/stroke_vector_mapping.py --warps work/shape --output work/views
python -m onestroke_model.revision.form_geometry --output work/form.csv
python -m onestroke_model.revision.family_layout --output work/layout.csv
python -m onestroke_model.revision.gallery_layout --output work/gallery.csv
```

Switch back to a separate checkout of this branch with its public
evidence tables. Set the paths to the bundle and the three private forms.
Run the registered-mass step here because it reads the archived direct-ink
alignment table. Pass the new questionnaires only, never a mixture of panels.

```bash
python -m onestroke_model.revision.registered_mass --root "$BUNDLE" --output "$BUNDLE/work/mass.csv"
python -m onestroke_model.revision.transfer_followup --views "$BUNDLE/work/views" --shape "$BUNDLE/work/shape/predictions.csv"
python -m onestroke_model.revision.structure_followup --geometry "$BUNDLE/work/form.csv" --layout "$BUNDLE/work/layout.csv" --gallery "$BUNDLE/work/gallery.csv" --mass "$BUNDLE/work/mass.csv" --forms "$FORM1" "$FORM2" "$FORM3"
python -m onestroke_model.revision.structure_followup --check --forms "$FORM1" "$FORM2" "$FORM3"
python paper/tools/build_transfer_report.py
```

The public CSVs contain derived counts, method outputs and comparison
keys. Individual ratings, images, checkpoints and caches remain private.
