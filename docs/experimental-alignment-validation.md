# Experimental ribosome alignment validation

These are research scripts and reproducibility workflows, not a production
STA engine or an additional GUI feature. The core PickyMate-RKJ application
is unchanged. The workflows are manual opt-in to avoid downloading large
volumes on every push. Run them from GitHub Actions after merging, or locally
with the commands in the workflow files. The original successful runs are
linked below; workflow trigger changes in this PR do not change the algorithms.

## Dataset and provenance

All experiments used the author-submitted EMPIAR-10988 TS_028 reconstruction
and cytosolic ribosome point annotations from CryoET Data Portal dataset
10000, at 13.4808 Å/voxel. The original reference fixture is
[builab/subtomo2Chimera](https://github.com/builab/subtomo2Chimera), pinned
to commit bba776d1022505de928f49547bf32d081506769e. The omitted-subunit
experiment uses [PDB 7B7D](https://www.rcsb.org/structure/7B7D).
There are no independently known orientations in the point annotations.
The same tomogram is used for all three experiments; they are not independent
dataset-level replications. Contrast sign was chosen using centered density.

## Experiments and verified results

| Experiment | Real particles | Offset controls | Main result | Run |
|---|---:|---:|---|---|
| Coarse full-80S reference alignment | 512 | 128 | Reference correlation 0.934 vs control 0.550; held-out half correlation 0.061 | [47283688748](https://github.com/rkjensen/PickyMate-RKJ/actions/runs/47283688748) |
| Independent spatial-half refinement and random starts | 4000 | 4000 | Half-map correlation 0.878 vs 0.764 in 55–95 Å band; held-out 36–45 Å correlation -0.005 vs -0.019 | [47284608406](https://github.com/rkjensen/PickyMate-RKJ/actions/runs/47284608406) |
| LSU-only fitting, SSU omission | 2800 | 2800 | Withheld SSU model correlation 0.605 vs 0.067; local half-map correlation 0.866 vs 0.507 | [47285414338](https://github.com/rkjensen/PickyMate-RKJ/actions/runs/47285414338) |

The respective successful experiment commits were 7c4eb15f3089eac584d3f14432959b178fac7cce,
34aa81e8958595e82d81055515f90bb6aa0f400f and 0eb4acdad4ce85f6b7411df8c060a8fde3bf93d7.
Download the original MRCs, images, orientation arrays and reports from the
run artifacts while retained by GitHub. The scripts do not commit source
tomograms or experimental maps to the repository.

The LSU omission used only 60S atoms for its fitting model and mask; the 40S
model was evaluated after orientation/shift fitting. Mean omitted-region
density excess was 0.08045 and 0.07511 in the experimental halves versus
0.02901 and 0.02054 in controls. The 36–45 Å held-out SSU correlation was
only 0.046. This supports low-resolution recovery of omitted density but
does not establish unbiased reconstruction or a resolution claim.

## Limitations and review gates

- The original particle annotation process can itself introduce selection
  bias. A withheld subunit is not equivalent to a fully independent dataset.
- Directional spectral weights are empirical, not a tilt-geometry-derived
  missing wedge or CTF model. The real-space averaging does not correct CTF.
- Masking, interpolation and Fourier filtering can leak signal between bands
  or across the LSU/SSU boundary. The shared starting reference and low-frequency
  map registration preclude treating the FSC as gold-standard resolution.
- Random-start convergence was weak; these starts do not establish unique
  ab initio recovery. The offset controls are matched in number but may differ
  in local composition, thickness and SNR and may contain unannotated particles.
- Spatial half separation limits overlapping boxes across halves, but does not
  provide independence across acquisition sessions. The current search is coarse,
  and orientation and translation are not jointly optimized.
- Outputs from these research scripts must not be used as verified RELION
  particle orientations without explicit frame and center validation.

## Next validation priorities

1. Synthetic injection into realistic backgrounds using measured tilt geometry:
   verify rotation/translation recovery, handedness, center/axis conventions
   and Fourier support, including near boundaries and non-integer shifts.
2. Actual tilt-series geometry and CTF-aware weighted scoring and averaging;
   compare with a standard RELION/Warp/M or STOPGAP workflow using identical
   particles, sampling, frequency cutoffs and half assignments.
3. Independent tomograms, ideally a different acquisition and molecular species:
   hold out entire tomograms and use independent half-set refinement; test
   phase-randomized references, matched spectrum/noise controls, 60S-only and
   40S-only reciprocal omissions with exclusion margins outside the fitted
   subunit and preregistered evaluation regions. Report directional FSC,
   mask-corrected FSC and confidence intervals, not a single correlation.
4. Production curation benchmark: use verified coordinate conventions and
   independent one-to-one ground truth, track precision/recall, unique particle
   recovery, human annotation time and held-out STA quality. Compare rankings
   with template score alone and upstream PickyMate. Repeat across species,
   data quality and model preprocessing.
5. Real RELION 4/5 and Warp export/import round trips: nonzero shifts, mixed
   binning, centered Å coordinates, multiple optics groups, orientations,
   fractional coordinates and stable UIDs. Verify landmark positions and
   a downstream refinement using exported files. Actual GPU embedding runs
   on SLURM, GUI memory/latency at 100k+ candidates and restart recovery.
