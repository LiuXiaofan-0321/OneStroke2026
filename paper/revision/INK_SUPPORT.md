# Exploratory ink-support control, 26 December 2026

The previous handwriting analysis already showed low foreground coverage by
the frozen B2 parser. This motivates a follow-up. The rule below was written
before computing its metrics. The project and CCSE results are exploratory.
No new human ratings enter this comparison.

Use the released B2 checkpoint and the original validation thresholds on the
padded 512-pixel canvas. Retain the original parser output as the baseline.
Compare it with two deterministic alternatives on the same images.

1. Intersect each family mask with observed ink (gray level below 240).
2. Keep every family retained by step 1. At an ink pixel still lacking a
   label, assign the family with largest sigmoid output, with the lowest
   index winning a tie. This forces coverage and may introduce family errors.

Compare five-family macro Dice, exact single-family agreement and exact
crossing recovery. A silhouette Dice improvement alone would be tautological
relative to thresholded ink. Evaluate the downstream dominant family on the
same visible removals with the same refined registration. A restriction
cannot change votes on correctly registered visible ink. The primary
contrast for this exploration is step 2 minus the original parser.
Report the project test set, CCSE-HW and CCSE-Kai, including a separate
analysis on the typeface images without empty masks. Draw paired resamples
of project identities or external images. Do not fit or select thresholds
on the external labels, tune the score on new ratings or replace the main
frozen predictions. No additional model parameters are learned.
