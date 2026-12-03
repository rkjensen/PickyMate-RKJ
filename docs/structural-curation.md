# Structural curation (RKJ 0.2 development)

From the Structural menu, select particles using the gallery or UMAP first.
Aligned preview gallery is limited to 96 selected particles; supports three
central views and XY projection. It is an on-demand preview, not a replacement
for the full gallery. Averages use explicit XYZ reference-to-observed rotation
matrices, trilinear interpolation and valid-voxel support. Choose unaligned
or either labelled Euler convention; verify the RELION transpose convention
with known asymmetric landmarks before using experimental data. Averages
are not corrected for missing wedge, CTF, dose or per-particle weights.
Export MRC average and support map. Computation runs on a cancellable worker.
Duplicate review uses a physical distance threshold and current rank/UID
priority; only selects suspected duplicates, never removes them.

Feature explorer shows histograms and two-dimensional scatter with numeric
ranges on any two finite numeric descriptors; apply selection to UMAP and
gallery. It operates on a snapshot (reopen after editing) and samples up to
20,000 points for display only. All candidates participate in filtering.
Save checkpoint copies the working directory including hidden STAR mapping;
open the resulting working directory with --working_dir to restore as a
separate branch. External embedding files are referenced rather than copied.

## Benchmark
```bash
pickymate-rkj benchmark labels.csv results --embeddings e0,e1,e2 --context membrane_distance_A,local_std
```
CSV requires tomogram,label (0 or 1), template_score and named features.
Use independent ground truth, common candidate sets and consistent model
preprocessing. Outputs per-tomogram average precision, descriptive recall
at fixed precision and full PR curves for template ranking, original
contrastive Mahalanobis, shrinkage, embedding logistic, and optionally
context-only and combined classifiers. Each test tomogram is held out.
No annotation effort or human timing is inferred; no experimental dataset
has been benchmarked by this change.

## Spatial
```bash
pickymate-rkj spatial coords.txt accessible.mrc spatial.json --max-distance 500 --bins 25 --simulations 99
```
Coordinates XYZ in voxels, mask in ZYX, isotropic voxel size in Å.
Reports nearest-neighbor mean, pair counts, and pair enrichment relative to
fixed-count uniform samples of the accessible mask. This is a geometry-
conditioned 3D voxel-center null, not an edge-corrected Ripley estimator or
membrane-surface null. Pointwise envelopes are not simultaneous tests.

Segmentation overlay: load registered binary mask from Structural menu;
central slice in translucent cyan, independent of contrast and pick markers.
Template overlay / recenter suggestions: choose matching cubic MRC and
orientation. Preview the first particle with template contour; compute
bounded real-space correlation shifts and export suggested XYZ coordinates.
No automatic coordinate edits (existing embedding/STAR associations could
otherwise become stale). The reference and tomogram must have matching
contrast convention and sampling. The Python fourier_average function
accepts explicit pre-aligned FFT-grid weights; no automatic missing-wedge
weight estimation or GUI integration.

Packaging is renamed pickymate-rkj (distribution only; Python package and
launch commands unchanged). PyPI publication is manual and requires
fork-specific trusted publishing credentials. Do not install both
distributions in one environment because their Python module names overlap.

Remaining: real-data orientation verification, tilt-derived missing-wedge
weights, full aligned gallery caching, safe recenter application, spatial
cross-species/orientation statistics, GUI HPC submission, upstream visual
baseline review and further real-data integration tests.
