# Experimental validation: EMPIAR-10988

GitHub Actions run 47138103242 loaded actual tutorial coordinates and TomoTwin
embeddings (8,185 and 16,737 candidates; 32 dimensions). All five alternative
ranking methods generated finite scores for 8,085 and 16,637 candidates,
respectively, using arbitrary reference groups of 50 from either end of the
list. This is a numerical smoke test, not a biological accuracy result.
The EBI archive refused the connection for the independent annotations and
TS_028 reconstruction, so the benchmark and density tests did not complete.

To reproduce with files already downloaded to a workstation:
```bash
python tools/validate_real_data.py --mode embeddings --out validation-embeddings \
  --truth-027 /path/to/TS_027_ribosomes.csv --truth-028 /path/to/TS_028_ribosomes.csv
python tools/validate_real_data.py --mode volume --out validation-volume \
  --volume /path/to/TS_028.rec
```

The optional portal source is restricted to author-submitted data from dataset
10000 at original sampling; verify coordinate registration with the original
EMPIAR files before interpreting metrics. The ranking baseline uses the
candidate list order, not actual template-matching scores. The matching radius
is 10 voxels, and recall is relative to candidates labelled positive, not
all annotated ribosomes. A real STAR orientation dataset is still necessary
to validate RELION Euler conventions. Generated STAR rows and imposed rotations
in the real-density test are engineering checks only.

## Held-out ranking results

Run 47138558456 retrieved author point annotations for TS_027 (1,673 deposited
points) and TS_028 (5,305 deposited points) from CryoET Data Portal dataset
10000. 1,319 and 3,749 candidate rows matched within 10 voxels, respectively.
Mean AP across the two held-out tests: template order .6193, Mahalanobis
.7974, shrinkage .7940, embedding logistic .7948, nearest-neighbor context
alone .2917, combined .8181. Combined AP was .8393 and .7970 respectively;
recall at descriptive 90% precision was .2494 and .00027. These preliminary
results do not establish superiority across datasets. Original coordinates
versus portal registration still need checking, and candidate labels are
proximity-based, not one-to-one ground-truth assignments. See CI artifacts
for per-tomogram PR curves and full metric tables.

## Independent RELION fixture

Run 47138860738 used the public subtomo2Chimera repository pinned at
bba776d1022505de928f49547bf32d081506769e (EMPIAR-10064). All 284 Euler
transforms agreed with the separately generated rounded ChimeraX matrices
(max component error .004999, translation error .004998 A). A 95-row
subset preserved all 25 columns and the optics block. The experimental
64-cubed average passed density crop, average, and self-recenter tests.
This is not alignment validation on individual experimental subtomograms.

## Coordinate grid diagnostic

Run 47139128127 downloaded the actual TS_028 MRC, but the strict zero-based
bounds check failed. The tutorial list ranges from 1 to 960, 928, 500
respectively, consistent with one-based coordinates, not proof of the
convention. The revised test explicitly reports edge candidates, uses only
strictly interior coordinates without changing their positions, and measures
label sensitivity to a hypothetical one-voxel shift. No production import
convention was silently altered.
