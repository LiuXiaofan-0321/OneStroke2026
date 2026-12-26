# Follow-up on cross-domain parsing and structural similarity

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
