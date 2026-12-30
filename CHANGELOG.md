# Changelog

## Unreleased

- `--ignore shims` also applies when DRBUDDI pairs the blips. Images that differed only in
  their `ShimSetting` were grouped together but still counted as separate blip groups, so
  they drew `drbuddi-no-opposing-pair` or `drbuddi-only-infeasible` and DRBUDDI was not used.
- A sidecar with an image's own name wins over a less specific one in the same directory.
  When several `.json` (or `.bval`/`.bvec`) files in one directory applied to an image, the
  grouping stopped with `ambiguous-json-inheritance` or `ambiguous-gradient-inheritance`,
  as the BIDS inheritance principle allows one applicable file per directory. Two layouts
  that break the rule are common and unambiguous: a prescan-normalized image beside the
  plain one (`sub-01_T1w.json` also matches `sub-01_rec-norm_T1w.nii.gz`, which has
  `sub-01_rec-norm_T1w.json`), and a gradient table shared by a complex pair beside one
  named for the magnitude (`sub-01_dwi.bval` and `sub-01_part-mag_dwi.bval`). The file
  with the image's own name is now used alone, the others in that directory are ignored
  for that image (not merged in), and a `sidecar-superseded` warning names both. Without
  an own-name file the error stands. Files in other directories inherit as before.
- Fieldmaps that belong to another modality are left out of the grouping. A fieldmap no
  DWI links to is another modality's when its `B0FieldIdentifier` is named by an image
  outside `dwi/`, `fmap/` and `anat/` (a BOLD run's `B0FieldSource`, say), or when its
  `IntendedFor` names only images outside `dwi/`. Such fieldmaps used to draw
  `unlinked-fmap`, `estimation-unused` and `intendedfor-missing-target` warnings, and a
  curated one counted as fieldmap curation, which switched off the reverse-PE pairing of
  uncurated DWIs. A fieldmap linked to nothing is still reported as `unlinked-fmap`.
- The fieldmap-less correction is chosen by a method (`--sdc-fieldmapless-method`: `topup`
  for SyNb0 + TOPUP, `syn`, or `unpile`, which is experimental) and an anatomical reference
  (`--sdc-anat-reference`: `synb0`, `invt1w`, `t2w`), with the issues each combination
  raises, instead of `auto` and the rule that a T2w selects a correction by itself. The
  correction stays off by default (`none`): an output no fieldmap reaches is left uncorrected,
  and the `no-sdc` warning names the flag that would correct it: SynB0 + TOPUP when the subject
  has a T1w, the experimental unpile against the T2w when a T2w is all there is. The
  `synb0-requires-t1w` error names unpile the same way.
- unpile is a correction method of its own (`CorrectionMethod.UNPILE`), planned for every head
  motion method against the synthetic b=0 or the T2w, with a GRE fieldmap that also lists the
  series as its prior.
- The cohort dashboard tracks T1w presence.
- Fix a dataset that sits below a directory named `sub-*` (e.g. a per-subject working
  directory, `work/sub-01/data/sub-01/dwi/`) being read with the wrong datatype, so its
  images were neither DWIs nor fieldmaps. The datatype is now read from the file's own
  directory instead of from the first `sub-*` component of the absolute path.
- Add documentation site.
- With a `MultipartID` anywhere in a subject, no concatenation is guessed: a series
  without one is its own output, even when it shares a distortion or a fieldmap with
  another series. Subjects with no `MultipartID` are grouped as before.
- Reverse-PE pairing is inferred only for subjects with no linked fieldmap. A link in one
  session (`B0Field*`, or an epi fieldmap's `IntendedFor`) now stops the inference in every
  session of the subject; the check used to be per session.
- Stop mentioning qsiprep's deprecated `--denoise-after-combining` in reports. Series
  are always denoised on their own; the concepts page explains how to concatenate
  series yourself before running qsiprep if you want them denoised together.

## 0.4.1 (2026-09-23)

- Pair reverse-PE DWIs past a GRE IntendedFor; run single-warp corrections per encoding (#12)

## 0.4.0 (2026-09-09)

- Add a session axis to grouping (#6)
- Fix the "auto" setting in the web apps (#7)
- Refactor so all the domain knowledge goes in one spot (#8)
- Robustly handle phase and magnitude (#10)

## 0.3.1 (2026-09-03)

- Replace the fieldmap-less flags with `--sdc-anat-reference` / `--force sdc-anat-reference`

## 0.3.0 (2026-09-03)

- Add group-level dashboard (#2)
- Rename repository from QSIPlan to qsiplan (#5)
- Switch to bids2table (#3)

## 0.2.0 (2026-08-26)

- Add `--ignore pepolar-dwis` to prevent using DWIs for SDC. This allows users
  to preferentially use `fmap/*_epi` fieldmaps, or to ignore fieldmaps and
  pepolar-dwis to force fieldmap-less corrections.

## 0.1.0 (2026-08-26)

- Initial release: a `qsiplan` CLI that shows how QSIPrep will process a BIDS
  dataset.
