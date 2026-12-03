# RKJ development branch

This fork extends the upstream GUI, gallery, UMAP, session pooling and original ranking.

## Installation
In a fresh Unix environment, from the repository root:
```bash
conda env create -f environment-rkj.yml
conda activate pickymate-rkj
```
For a pre-existing environment use `pip install -e '.[dev]'`.

## Ranking and active review
Select the original method, shrinkage Mahalanobis (Ledoit–Wolf), cosine, kNN,
regularized logistic, or uncertainty sampling in the ranking dropdown.
Logistic and uncertainty modes need separate positive and negative references
and a disjoint target. Scores are not calibrated probabilities. No particles
are automatically removed.

## RELION STAR import and export (experimental)
Import through the ordinary picker, embedding wizard, or command-line flags
`--particle_lists` / `--embedded_particle_list`. The STAR rlnTomoName must
exactly match the open tomogram basename when present. Centered Angstrom
coordinates use shape/2; legacy coordinates use the source coordinate pixel
size (GUI prompt or --star-coordinate-apix). Origin shifts are subtracted by
default; --star-ignore-shifts disables them. --apix overrides display MRC
voxel size. Legacy pixel shifts assume the legacy coordinate pixel size.
Session CSVs can override these three settings per row. Validate coordinate
conventions on landmarks in real RELION 4/5 data before production use.

File > Export Confirmed to RELION STAR writes a filtered original STAR.
File > Export dataset / classes to STAR exports all session tomograms, or
the current one outside a session. Leave class mapping blank to preserve
original classes and export Confirmed, or enter e.g. Ribosome=1,FAS=2.
Separate class files are optional. Rows from an identical original source
are combined; different sources remain separate to avoid incompatible
optics/group identifiers. Original angles, origins and auxiliary blocks are
preserved. The .relion directory contains snapshots and UID mapping; back
it up with the working directory. Manual/moved/unmapped picks are rejected
rather than inventing metadata. No automatic merging of distinct sources.

Headless equivalent:
```bash
pickymate-rkj export session.csv reviewed/
pickymate-rkj export session.csv species/ --class-set Ribosome=1 --class-set FAS=2 --separate-classes
```

## Context features and multiclass prediction
Generate optional per-particle physical descriptors offline, after importing
particles and saving the working directory:
```bash
pickymate-rkj features TS_001_picks TS_001.mrc --mask membrane.mrc --axes axes.csv --score-column rlnAutopickFigureOfMerit
```
The mask and axes/score flags are optional. The mask is a registered binary
0/1 MRC with the same ZYX shape and grid as the tomogram. axes.csv has
uid,axis_x,axis_y,axis_z in the display XYZ frame; the code deliberately
does not guess RELION Euler-angle conventions. The features CSV is stored
as .rkj_features.csv beside the working set files. Columns:
local_mean, local_std, local_gradient_energy (image statistics, not a
calibrated local SNR); nearest_particle_A (distance to other current picks,
including rejected picks); membrane_distance_A (unsigned nearest boundary
distance); membrane_axis_abs_cos (local PCA surface normal alignment);
template_score (chosen ORIGINAL STAR column, not mutable ranking score).
If you provide external features, use the same CSV with uid,x,y,z and numeric
feature columns. Regenerate after moving, adding or deleting picks (nearest-particle distances depend on the complete list); missing or non-finite
values in selected columns are rejected. Feature extraction can use
significant memory on large dense membrane masks.

File > Multiclass / combined feature prediction: choose an unlabelled target,
two or more labelled sets, an embedding space and optional comma-separated
feature columns; choose local or pooled session training, context weight,
and sort mode. Output CSV has UID, coordinates, suggested set, class scores,
confidence and uncertainty. The gallery is reordered but classifications
are not committed. All labelled sets need at least two embedded examples.
Training-only scaling and block normalization avoid dimensionality bias;
use held-out tomograms to assess generalization. Scores are uncalibrated.
For pooled context use identical feature definitions/units in all tomograms.

## SLURM embedding generation
Provide a CSV with tomogram,picks and optional embedding_volume,working_dir,
apix,star_coordinate_apix,star_ignore_shifts. Paths are manifest-relative.
For CryoSIAM specify a registered denoised embedding_volume. For TomoTwin
use data and sampling appropriate for the model. Install the upstream
model environment separately. Generate the job plan from the curator env:
```bash
pickymate-rkj prepare-slurm inputs.csv jobplan --method tomotwin \
  --model /path/model.pth --model-python /path/envs/tomotwin/bin/python \
  --repo-root "$PWD" --partition gpu --gpu gpu:1 --parallel 4
bash jobplan/submit.sh
# after all embedding jobs succeeded:
pickymate --session jobplan/session.csv
```
The planner snapshots STAR metadata and freezes coordinate order, writes an
array submission script, isolated per-task outputs and a session manifest.
No jobs are submitted automatically. Worker verifies coordinate checksum
and expected output, stages outputs and marks successful jobs for reruns.
Paths must be visible from compute nodes; adjust SLURM account/partition,
GPU resource syntax, memory and time for your cluster. Real GPU runs need
validation; a mock worker test exercises the orchestration only.

## Tests and limitations
```bash
QT_QPA_PLATFORM=offscreen pytest -q -k 'not test_golden'
```
Visual goldens are intentionally separate: new controls change the appearance.
Inspect uploaded CI screenshots before regenerating local goldens with
PICKYMATE_UPDATE_GOLDEN=1. Original tests are preserved. No new scientific
performance claims, actual GPU benchmark, real RELION round-trip or
large-dataset GUI latency measurements are made.
