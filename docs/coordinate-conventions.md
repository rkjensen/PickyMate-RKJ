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
