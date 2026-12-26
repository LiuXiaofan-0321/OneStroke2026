# Additional experiments for the IJDAR revision

**Status before the CUDA handoff.** The subsequent [CUDA report and re-rating](RTX5080.md)
are documented separately to preserve the sequence of decisions below.
This file preserves the sequence of plans, including
planned experiments that have no result in the current paper. The completed
comparison uses 15 overlapping fits with their deterministic single-label
projection. Separate exclusive training, auxiliary-loss interventions, the
matched label budgets and B2 transfer to the typeface test were not completed
as a full grid and are omitted from the results. CCSE-Kai appears only in
the annotation audit and the 433-image paired projection comparison.
The original ratings were recovered and reanalysed. Independent follow-up
instruments have no results yet. The [guide](README.md) lists the exact
outputs for the current version.

This is a dated analysis plan, 25 December 2026. The original outcomes were
already known. This is neither a preregistration nor an independent replication
of the old human study. The submitted source is the 17 September snapshot at
`paper/releases/2026-09-17-submission`. The starting tree is `8ffc2a8`.

## What does the parser contribute?

1. Recover the project data from the original acquisition commit. Check all
   stacked targets, the exclusion contract and both splits. Audit construction
   of the sixth channel, pair selection and glyph reuse.
2. Preserve all 18 training results and their original aggregation. Measure
   overlaps separately from overall segmentation. For an auxiliary CPU-scale
   U-Net experiment, use the same character folds as the published development
   table. Every prediction for a pair must come from training on other
   characters. The earlier delivery B2 saw training glyphs in this cohort and
   cannot serve as this control.
3. Cross-fit four U-Net variants with identical initialization within seed,
   batches and augmentation. Compare independent overlapping predictions to an
   exclusive softmax, remove endpoint supervision, and remove boundary
   supervision. Use seeds 20260811, 314159 and 271828. Train 40 epochs without
   test-based model selection. Pool pixel counts across held-out images
   separately by seed. Define overlap as two or more positive direction
   families. Report overlap detection F1 and exact recovery of the direction
   set conditional on true overlap. Include a within-head control that removes
   all but the largest positive direction logit at inference.
4. Use the exact frozen ASDS on the 150 development pairs. Compare direct
   thresholded ink, annotated union and cross-fitted predicted union. Compare
   no alignment, centroid translation, constrained search, individual terms,
   leave-one-term-out, equal weights, pixel overlap and shape baselines. Audit
   differences with paired character resampling and within-character ordering.
   Reuse the historical grouped weight selection separately.
5. Keep the original single-cell diagnostic benchmark. Count empty findings
   as failures. Separate hit, exact match, multicell extent, direction,
   sign and joint correctness. Quantify how the metric changes with the
   number of true cells and with the two reference styles. Use matched
   baselines, including use of the silhouette alone. Never call a model
   prediction a ground-truth segmentation.
6. For a new image-level test, remove visible ink of a known family or
   stroke while preserving overlapping ink contributed by the other strokes.
   Rerun both rasters through the parser. Use image differences for spatial
   support and predicted families for attribution. Compare with a
   geometry-only, local orientation rule and a learned direct-ink feature
   baseline. Report the failure of either method, even on a negative result.
   Treat this as controlled intervention evidence, separate from feedback
   ratings on natural pairs.
7. Apply the unmodified B2 delivery model to the two official CCSE test
   splits with no test calibration. Never train on CCSE images. Evaluate
   on the common ontology below, plus an ambiguity check. Keep all images,
   include the number of eligible visible edits, and report image-level
   uncertainty with the absence of writer IDs disclosed. External parsing
   and external score validity answer different questions.

## CCSE crosswalk fixed before inference

Use CCSE's official COCO polygon IDs. Map whole strokes to the five project
families using the acquisition project's historical direction legend
(`StrokeSegmentation/essay_pic/stroke_to_vector_1 11.56.56.png` in
`7cffa3fbb29c5cbea8c9f7f3e485614b9ba77e49`).

| Family | Conventional description | CCSE IDs |
|---|---|---|
| 1 | vertical, vertical hook, curved hook and vertical lift | 19, 25, 1, 24 |
| 2 | left-falling and rising | 4, 3 |
| 3 | horizontal | 8 |
| 4 | right-falling, dot and oblique or reclining hook | 2, 18, 7 |
| 5 | compound or residual | 5, 6, 9–17, 20–23 |

ID 16 merges horizontal-hook and horizontal-left-falling strokes. The latter
is compound and the former can be family 3, so exclude its support in a
sensitivity analysis. No endpoint targets are available. Evaluate silhouette,
direction and overlap separately. Pixel counts at intersections can depend
on both the source annotation convention and rasterization. For a more
conservative single-stroke check, use only horizontal, vertical, left-falling
and right-falling strokes (IDs 8, 19, 4 and 2), ignoring all other annotated
pixels. Neither zero-shot test equates CCSE's labels to the project labels.

## Independent follow-up

The public development table contains means, not three individual returns.
Do not reconstruct missing ratings. The old 100-pair candidate file was never
frozen and its selection algorithm can reuse a glyph. For a new follow-up
take 100 same-character pairs with **200 distinct instances**, without
replacement after excluding every development instance. Select and order
without scores. Keep a second, separately analysed block of the 150
development pairs for independent re-rating and direct panel comparison.
Ten per cent hidden repeats per block are for intra-rater statistics only.
An optional final block asks for a salient region on one new pair per
character, after scalar judgments. Raters see neither scores, hypotheses,
instance identifiers, repeat flags nor the key.

The primary new analysis is Spearman correlation between the frozen
annotated-union ASDS and the independent mean rating on the 100 new pairs.
Direct ink and cross-fitted ASDS are paired comparisons. New judgments on the
150 development pairs measure sensitivity to the panel. Do not merge them
with author scores as the independent primary outcome. Report individual
results, agreement and repeat consistency with character-cluster intervals,
report missingness explicitly, and never count a repeat as an extra pair.
With one return there is no inter-rater estimate. With two the interval
conditions on those two raters. A third is desirable. No generalization to
a population of teachers, unseen writers or new character identities follows
from this design.

## Exploratory mixed-transform check

The translation-only edit can be unusually easy because the intact
foreground can match exactly. After inspecting pilot examples, add
one stress condition per standard-test glyph. Compose the deletion with
a bilinearly sampled scale of 0.975 or 1.025, a rotation of ±1.5 degrees
and the same 12-pixel displacement. Pair with a placement-only control
under the same warp. The score-independent hash fixes signs. Report
spatial support and attribution as above, plus the fraction of pairs in
which residual ink is larger for the edited image. Keep these results
separate from the original translation-only intervention. No threshold
or classifier is fitted to either outcome.

## Follow-up analyses of attribution

The first 120 natural comparisons use a B2 trained on other instances of
those identities. After inspecting those results we added a separate
question about training exposure. Keep the 120 pairs and their roles and
take the same direct-ink alignment. Supply to each auxiliary U-Net only
its held-out characters. Restore its masks to the same evaluation canvas.
Compare the overlapping head against its one-label projection, the
exclusive model and the loss ablations. Use the fixed visible allocation
target and the following two levels of comparison.

* Histogram intersection by sign, cell and direction on each natural
  pair, with and without changes inside common ink.
* Mean histogram intersection of the per-pixel direction shares on all
  visible changes and on true crossings alone. Group per-pixel sums by
  character, then pool before division. Retain all seeds in every draw.
  A single family cannot attain more than half credit at a crossing.
  Only the all-pixel and paired distribution measurements address how
  much this representational constraint matters to the whole comparison.

For image interventions we also include the planned orientation control
and a contextual baseline using the local moment regressor from the
natural test. The former uses only the principal axis and elongation
of the observed ink difference. The latter sees a neighbourhood of the
ink on the side with the change, without using a neural segmentation
mask. Neither receives the true transform or the edited region. These
are secondary comparisons. The original comparison against the
descriptor SVM is retained regardless of the additional results.

## External identity check with named calligraphers

The historical cache includes only seven same-character pairs across two
styles. As an additional check we use HCSU v1.1 (Tie and Bei only, not
Wild) from Yao, Liu and Ye. This extension is specified after examining
the metadata and before running scoring. The criterion is character
identity across different calligraphers and media. Neither a teaching
judgment nor perceived structural similarity is observed here.

Keep the original written character and its normalized metadata label
identical between query and gallery entry. Exclude the two historical
cache calligraphers, project and cache character names in either field.
For each remaining ink-manuscript author/script and different rubbing
author/script, count shared identities. Process pairs in descending
count order with ties resolved lexicographically. Greedily keep previously
unused authors with at least two unused common identities. Neither
calligrapher nor identity recurs in another group. Use all within-group
query/reference combinations, with manuscript ink as query and rubbings
as references. Keep small groups. Never inspect any scores to form them.

Before inference this gives 22 dyads, 44 named calligraphers and 139
queries with 2–10 gallery members each (979 comparisons). Apply the
frozen B2 v1 model, project threshold and registration unchanged to
grayscale images on the same evaluation canvas as in CCSE transfer.
Compare direct aligned IoU, unaligned and aligned direct ASDS, predicted
ASDS, and predicted production and coverage. Give a zero parser score
for a blank parsing, and report it. Within a query, rank the correct
match against each incorrect match, giving half credit to ties. Average
over queries, then equally over dyads. Also count top-one retrieval,
fractionally for ties. Resample intact dyads 10,000 times with fixed
galleries. This is a restricted, small-gallery check of the identity
signal. It does not validate assessment against independent teachers.

## Annotation budget sensitivity

To give the low-resource description a measured scale, add two smaller
training sets without viewing their outcomes. Keep the 5 character folds,
3 training seeds, fixed thresholds, optimization and augmentation of the
overlap U-Net. For each seed rank the training examples separately within
each character by a deterministic hash. Keep either the first example or
the first four. In each epoch show four instances per retained training
character in both conditions, repeating the lone example with independently
drawn augmentation in the first condition. Corresponding batch positions
contain the same character in both conditions. This fixes the number of
updates, the character sequence and the random augmentation draws. No
held-out example may enter either set. Pool out-of-character counts as for
the other ablations. The primary descriptive contrast is four minus one
for macro family Dice, with overlap and endpoint measures tabulated for
context. The full-data model makes more updates. It is not an
update-matched comparator for either of these small budgets.

## Exploratory withholding of local proposals

The mixed edits left a non-trivial residual even on their placement-only
controls. After seeing these residuals we added a separate test of deciding
when to issue a proposal. The threshold is the nearest-rank 95th percentile
of the control residuals for all other characters. Apply a strict exceedance
to both the edited and unchanged version of every withheld glyph. Report
false positive rate, sensitivity, mean cell IoU with silent cases counted
as zero and joint family/peak success over all edited cases. Also compare
the residual of each edit with all control values by AUROC. Refit each
threshold inside each of 10,000 character-cluster resamples. This exploratory
rule uses no judgments and cannot define a pedagogical threshold.

## Amendment after screening for possible re-rendering

Before looking at held-out annotation-budget results, we inspected all
7,070 unordered within-character pairs in the QC sample. Many different
rasters are strongly nested in a systematic pattern by sample index. This
can arise when a similar trajectory is rendered at a different width.
Neither writer identity nor stored pen paths are available to establish
that interpretation. We treat these as potential dependencies.

Use two conservative groups per applicable character. Link indices 19 and
20 for each character. Also link indices 15 to 17 for identities 20 to 39.
Treat all other records as singletons. This diagnostic is exploratory and
does not change any original split, archived score or label. We will
report within-group versus cross-group results for the 120 natural test
pairs, a maximum set of development pairs that share no such group, and
sensitivity of the main predictions to one representative per group.

For the auxiliary budget experiment retain the first ranked training
image, then take the next three from distinct groups, skipping subsequent
members of the same group. This leaves the single-example condition
unchanged. No four-example result or test outcome was available when
this amendment was made.

The original v2 forms and their key stay fixed. For any new study begun
after this amendment, version v3 excludes entire groups represented in
the original panel and uses at most one representative of a group in
the new block. Use one version per study. Never combine versions or
ask readers who began v2 to restart. Preserve any v2 returns and report
the original v2 estimand together with a separate sensitivity analysis.

## Original returns recovered during revision

The study lead supplied the three original coded CSVs and identified the
collaborating specialist and the two author-raters. The hashes match the
historical provenance record. This remains the original development panel.
The original score choices were influenced by all three raters. We examined
the individual fixed-score correlations and the archival reliability
statistics before adding the following descriptive sensitivity checks.

* Retain all 150 canonical rows. Verify every identifier, character,
  consent flag and pair mean. Treat 15 repeat items as 15 character
  clusters with three readers each. Use the same 10,000 character draws
  for paired differences and retain the three readers as fixed.
* Report pairwise weighted kappa, repeat consistency, ICC(2,1) and
  ICC(2,3). Compare annotated, thresholded and character-held-out
  silhouettes with each rater, the two-author mean, the three-person
  mean and the median. Repeat the comparison for the collaborator on
  the 117 pairs without reuse of a potential rendering group. Also
  check ordering of copies within character and the sensitivity of
  the recorded-versus-direct gap to leaving out one character.
* Refit the 861 weight vectors on the two-author mean using the original
  five training folds, scoring the collaborator only on withheld
  characters. For an exact training tie prefer the weights closest to
  equal in squared Euclidean distance, then larger polar, grid and
  projection weights. Fit on the archived mask features and apply
  identical weights to corresponding direct-ink features. Refit in each
  character draw. Keep all results, regardless of direction. This
  separates a new weight search from one reader's judgments, while
  leaving that reader's influence on feature design intact.

These are post hoc analyses. Report pointwise intervals. Avoid treating
one collaborator or a small gap for an annotated mask as evidence of
benefit from a learned parser for independent evaluators. Release only
aggregate statistics. Keep input files, free text, respondent metadata,
pair-level responses and presentation codes out of the public project.

## Transfer checks prompted by the handwritten result

With CCSE-HW scored and before inspecting any CCSE-Kai result, we observed
an important reversal. The frozen B2 allocation underperformed the
residual SVM on the handwritten deletions. The primary results and
thresholds are frozen. Add two descriptive analyses.

1. Use existing counts on unmodified rasters. Partition all annotated
   foreground pixels into those with no family predicted, those with
   a nonempty but incorrect family set and those with the exact set.
   At deletion level, tabulate correct decisions unique to either method,
   complete abstentions and the largest confusion. Check whether more
   than half the residual having a label is a useful support criterion.
   Report coverage and paired B2 and SVM accuracies on exactly those
   cases. Tabulate the omitted cases too. The 50% rule is exploratory,
   not a trained confidence threshold or an alternative primary test.
   Retain the original unfiltered comparisons.
2. Test whether relative performance of the overlapping and exclusive
   U-Nets transfers beyond the project. No fitting, model selection or
   calibration on either CCSE source. Use every unedited CCSE-HW image
   and all CCSE-Kai images with complete annotation and an identity
   outside the project. Select the Kai subset only from the test
   metadata and empty-mask audit. Apply the shared padded canvas, then
   resize to the auxiliary 160-pixel input (bilinear for grayscale and
   nearest neighbour for targets). Compare all 15 overlapping fits with
   their 15 matched exclusive fits and the deterministic one-label
   projection. First pool counts over test images within a fit. Then
   average the 15 metrics with equal weights. There is no ensemble mask.
   Retain all fits in each of 10,000 paired image draws. The image is the
   resampling unit, not an image-by-model pair. Report family Dice,
   silhouette Dice and overlap metrics. The lower-resolution targets
   differ from the B2 targets, so compare heads only within this control.

These checks use existing masks and the original training grid. They
cannot identify an effect of a particular adaptation strategy, writer or
style. CCSE-Kai inference with B2 had already begun before this amendment.

## Granularity of the allocation criterion

The first histogram results leave a measurement question. How much
directional error can a signed cell histogram hide? A crossed pixel
with two recorded families gives any one-label output at most one half
credit there. But a different pixel in the same cell can cancel its
histogram error. We add this analysis after studying the B2 allocation
histograms, before measuring its pixel agreements.

Compare histogram intersection at two resolutions on each of the same
120 pairs and the same signed support. At the fine resolution average
the six-component intersections pixel by pixel. At the coarser resolution
aggregate by sign and cell first. Average both over the same pairs, and
report the difference with paired character uncertainty. Keep the
separate pooled-pixel analysis for the held-out U-Nets. Include the cell
prior, the local moment regressor and the frozen B2 model. Use the per-pair
ceiling for any independent one-label assignment as an analytic control
at each resolution. This control uses true labels and is not an estimator.
Compute it separately for every pair, without requiring the oracle choices
for a reused image to agree across different comparisons.

## Additional reports for the independent blocks

Before receipt of any independent judgments, add paired changes on the
150 common items in block B. For each fixed score subtract the original
three-person correlation from its correlation with the new mean. Preserve
the same character draws in both correlations. Summarize signed and
absolute changes in ratings and within-character ordering. In block C
count pairs of empty selections separately from agreement when at least
one reader marks a cell. These analyses are secondary. The original
block A primary endpoint and the issued forms are unchanged.
