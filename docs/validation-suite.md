# Validation suite: five priorities

This suite builds on PR #4 and brings the validation changes originally
merged into the experimental branch in PR #5 to the main branch for review.
It adds experimental preview math, independent validation tools, and an
atomic single-class pick save. It does not change
the default ranking, GUI averaging or production coordinate conventions.

## Verified runs

### 1–2. Known poses and nominal tilt-list Fourier support

[Run 47287095051](https://github.com/rkjensen/PickyMate-RKJ/actions/runs/47287095051)
used 48 real background crops per condition from EMPIAR-10988 TS_028 and
injected a resampled experimental 80S density at known poses. Half the poses
were on the 240-orientation search grid, half perturbed. Same reference
for simulation and fitting; noise is experimental background, not calibrated
detector noise. Translation ground truth was integer, up to 2 voxels.
The variance ratio is injected density variance / background variance.

| Variance ratio | Unweighted fraction within 30° | Wedge-aware fraction within 30° | Wedge-aware off-grid median error | Wedge-aware map correlation |
|---|---:|---:|---:|---:|
| 0.25 | 0.9375 | 1.0 | 8.78° | 0.9244 |
| 1 | 1.0 | 1.0 | 8.78° | 0.9726 |
| 4 | 1.0 | 1.0 | 8.78° | 0.9863 |

All translations recovered within 1 voxel. The deposited nominal angle list
was retrieved: 31 values, -30° to +30°. The portal reported detector tilt-axis
84.7°; the reconstruction-frame Y-axis used in the simulation is an explicit,
unverified assumption. Do not equate these nominal metadata with verified
reconstruction geometry. See the run report and rawtlt artifact. The
geometric central-slice footprint is not a physical reconstruction transfer
function; the illustrative isotropic CTF helper is not a per-tilt CTF/dose
model. Weighted averaging improved map correlation at variance ratios 1 and
4, but reduced it slightly at 0.25. No biological resolution claim.

### 3. External RELION comparison

[Run 47287660000](https://github.com/rkjensen/PickyMate-RKJ/actions/runs/47287660000)
installed Ubuntu RELION 3.1.3 and ran relion_reconstruct --3d_rot on the same
subtomograms and fixed poses as the Python implementation. Asymmetric phantom
with known cardinal rotations and nonzero shifts: real-space correlation
0.999765. 64 actual experimental ribosome crops: 0.914739. No map registration
or frame fitting on the evaluation data. Fourier agreement at spatial
frequency 1/62 Å approximately 0.90. This validates exported pose conventions
and fixed-pose reconstruction, not independent alignment accuracy. The
optional --refine mode runs two iterations of independent legacy CPU K=1
refinement without CTF. The generic compare_external_sta.py requires matched
UIDs and maps in an agreed coordinate frame; it never silently registers maps.

[Independent refinement, run 47288029335](https://github.com/rkjensen/PickyMate-RKJ/actions/runs/47288029335/job/144889356031)
completed on the same 64 extracted volumes using RELION 3.1.3, CPU K=1,
two iterations, and no CTF. Compared with the PickyMate result in the agreed
frame, the real-space map correlation was **0.5474**. Median per-particle pose
disagreement was **131.5°** and median shift disagreement was **3.99 voxels**.
The shared-pose correlation of **0.9147** above supports pose convention and
reconstruction parity; it does not establish independent pose recovery.
The independent algorithms used different search/scoring and regularization,
and experimental poses have no known ground truth, so the disagreement does
not identify which poses are correct. Independent alignment remains unvalidated.

### 4. Corrected one-to-one curation benchmark

[Run 47287364632](https://github.com/rkjensen/PickyMate-RKJ/actions/runs/47287364632).
TS_027: 8185 candidates, 1673 deposited centers, 1312 unique matchable.
TS_028: 16737 candidates, 5305 centers, 3757 unique matchable.
One-based candidate XYZ converted by subtracting one. Matching radius 10
voxels. Maximum cardinality bipartite training labels, ranked greedy unique
evaluation; no candidate can count the same ground-truth center twice.
Five random training samples per budget and both held-out tomograms.

| Method | Precision top 1000, 50 labels | 200 labels | 1000 labels |
|---|---:|---:|---:|
| Candidate order | .7355 | .7355 | .7355 |
| Original Mahalanobis | .1223 | .7897 | .8595 |
| Shrinkage | .7335 | .7959 | .8275 |
| Embedding logistic | .7562 | .8100 | .8165 |
| Combined | .8294 | .8403 | .8546 |

The 50-label collapse of unregularized covariance is a caution against
using it early with 32-dimensional embeddings. At 1000 labels it is again
competitive. Candidate order is a proxy, not actual TM score. Only two
tomograms in the same acquisition dataset; label counts are simulated effort,
not human annotation time. No downstream STA comparison or independent
acquisition/species replication yet. Inspect CSVs for per-fold values.

### 5. Production reliability

The same run passed a synthetic 100,000-particle offscreen Qt session import,
ranking, save, reopen and checkpoint. All coordinates and UIDs preserved.

| Measurement | Result |
|---|---:|
| Import | 56.71 s |
| Logistic ranking, 99800 rows (numerical core) | 1.97 s |
| Save and close | 1.47 s |
| Reopen | 58.34 s |
| Checkpoint | 0.002 s |
| Process peak RSS | 6637.7 MiB |

Import/restart and memory are bottlenecks, not numerical ranking. No UMAP
or interactive latency measurements on this test; synthetic volumes and
embeddings. Single-class files now use a temporary file, fsync and atomic
replace, with injected-write-failure regression test. This is not a
transaction across all class files, nor an actual power-loss recovery test.
Synthetic centered Å STAR with fractional shifts and two optics groups
round-trips metadata; GUI still rounds displayed coordinates to voxels.
Real RELION 5/Warp downstream round trip, model environment on GPU, actual
SLURM submission, and multi-class crash consistency remain unverified.

## Running

All heavyweight workflows have manual dispatch after merge. Tests run on
ordinary pushes. Follow the commands in the workflow files to reproduce
locally. Do not commit raw tomograms or generated large maps; artifacts are
retained by GitHub temporarily.

## Remaining acceptance gates

- Validate detector-to-volume transform, signed tilt angles and per-particle
  CTF/dose against actual projection matrices. Compare truly independent
  tilt-space refinements in RELION 5 or Warp/M/STOPGAP.
- Harder injection: off-grid rotations, fractional shifts, lower signal
  levels, model mismatch and per-tilt CTF; independent acquisition/species.
- Human curation time and downstream STA quality at equal review budget
  and equal particle count; real TM scores and independent labels.
- Optimize thumbnail/GUI loading for 100k particles; test UMAP, long sessions,
  GPU embedding generation, actual SLURM and crash consistency across sets.
