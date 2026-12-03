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
