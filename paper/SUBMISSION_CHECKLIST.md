# IJDAR Special Issue submission checklist

This checklist records the 17 September 2026 submission only. Use the
[current revision checklist](revision/AUTHOR_CHECKLIST.md) for the new version.
The former deadline, figure numbers and follow-up design below are historical.

## P0: required before submission

- [ ] Submit by **September 20, 2026**, selecting the Special Issue
  *Computer Vision Systems for Document Analysis and Recognition*.
- [x] Preserve the original 150-pair rating files, blinded assets, hashes, and
  hidden-repeat records.
- [x] Report the full ASDS candidate search, component ablations,
  character-cluster uncertainty, and character-grouped out-of-fold estimate.
- [x] Label `rho=0.556` as retrospective development and `rho=0.540` as
  internal validation; do not call either prospective or external
  confirmation.
- [x] Verify the raters' background metadata and disclose the author-rater
  relationship accurately.
- [x] Fill author names, affiliation, corresponding email, acknowledgements,
  funding, CRediT roles, code availability, and data availability.
- [ ] Obtain institution-confirmed ethics approval/exemption wording and
  confirm the consent-for-publication statement.
- [ ] Confirm whether project-owned qualitative glyphs may be included in the
  submitted source package and public repository.
- [ ] Create the separate versioned data archive and insert its permanent
  repository identifier in the Data availability statement.

## Statistical checks

- [x] Three seeds retained for all 18 formal segmentation runs.
- [x] Validation-only threshold calibration.
- [x] Exact duplicate leakage audit.
- [x] Character-disjoint split frozen before formal evaluation.
- [x] Reference-cluster bootstrap for perturbation statistics.
- [x] Paired alignment comparison.
- [x] Character-cluster bootstrap for human correlation.
- [x] ICC(2,1), ICC(2,k), and hidden-repeat reliability.
- [x] Post-rating ASDS development clearly separated from grouped internal
  validation and future external replication.
- [x] Direct-ink ASDS compared with parsed-union ASDS under identical frozen
  alignment and score settings.

## Manuscript checks

- [x] Springer Nature `sn-jnl`, `iicol`, `sn-basic`, `Numbered`.
- [x] Single-paragraph abstract within 150--250 words (241 words).
- [x] Six keywords (journal requirement: 4--6).
- [x] RQ-based introduction and contribution list.
- [x] Numeric bracketed citations and numbered reference list.
- [x] Six-channel definition figure with endpoint-only semantics; `keypoint`
  appears only as the backward-compatible software-schema identifier.
- [x] Generate and insert the frozen Input/GT/U-Net/DeepLabV3+/SegFormer-B2
  qualitative figure from the seed-20260811 formal checkpoints.
- [x] Real, verifiable bibliography; no provisional UniCalli citation.
- [x] Limitations include unavailable writer ID, within-corpus internal
  validation,
  small rater pool, and no universal aesthetic claim.
- [x] Draft compiles without overfull boxes or unresolved citations.
- [x] Remove every red placeholder.
- [x] Re-run complete 19-page main-PDF and one-page Supplementary visual
  inspection for the 2026-08-22 second version.
- [x] Re-run the page-count and overfull-box check for the 2026-09-17
  submission build: 20 main pages, 4 ESM pages, zero overfull boxes and zero
  undefined references; snapshot in `releases/2026-09-17-submission/`.
- [x] Open the manuscript with the cultural framing of calligraphy and its
  script styles, and make Fig. 3 self-explanatory in both the figure and the
  body text (2026-09-17).
- [x] Condense the same framing into the first abstract sentence and show
  three same-character cross-style pairs in Fig. 1(a) instead of one
  (2026-09-17); abstract 228 words, still inside 150--250.
- [x] Re-plate Fig. 1(a) on the figure's card grey with matching hairline
  frames and run the stage-label strip across the input column, so the input
  card matches the framed panels beside it (2026-09-17). Paper colour only;
  ink density preserved to within one 8-bit level and asserted at build time.
- [x] Verify the second-version page count against the Special Issue
  instruction.
- [x] Keep the final manuscript at or below 20 pages, including references,
  figures, and tables.
- [x] Draft 50--100-word author biographies in `AUTHOR_BIOGRAPHIES.md`.
- [ ] Have each author approve the biography wording and provide a separate
  author photograph.
- [ ] Select the correct Special Issue during submission.
- [ ] Archive code, configuration, hashes, tables, and analysis outputs.

## Language that is allowed

- “reference-conditioned structural agreement”
- “human-audited structural similarity”
- “calligraphy-domain raters”
- “domain-qualified raters”
- “development-stage ASDS result”
- “retrospective ASDS development”
- “character-grouped internal validation”
- “character-disjoint generalization”

## Language that is not supported

- “expert aesthetic score”
- “universal calligraphy grading”
- “writer-disjoint generalization”
- “stroke-order recognition”
- “ASDS independently achieves rho=0.556”
- “independent senior-expert panel”
- “prospectively confirmed ASDS”
