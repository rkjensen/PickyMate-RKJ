# Coordinate conventions

Internal saved picks and NumPy voxel coordinates are zero-based. External XYZ
imports offer a zero-based or one-based choice. CLI: `--coordinate-base 1`;
session CSV: `coordinate_base` column (0 or 1). Default remains zero-based.
Use 1 for the original GAPSTOP tutorial lists. This setting also applies to
coordinates embedded in a newly imported embedding bundle; row matching is
performed in the original input frame before conversion. STAR imports retain
their existing RELION-specific conversion and are not affected.

Invalid coordinates are rejected instead of clipped. Existing saved sets are
not shifted automatically: use a fresh working directory and reimport original
files if the old session used the wrong convention. Already clipped coordinates
cannot be reconstructed from saved positions alone. Integer voxel rounding is
unchanged. Manual dragging is allowed to reach voxel zero.

Embedding attachment now explicitly converts the incoming embedding coordinates before comparison to saved zero-based coordinates, with half-voxel tolerance; failed optional UMAP validation does not partially attach a new model. A second independent embedded particle list is refused (use a new working directory). HPC manifests accept coordinate_base for plain XYZ inputs and generate zero-based session coordinates. The included tutorial manifest specifies 1. Existing tutorial working directories must be rebuilt from original picks if imported previously with the wrong convention.
