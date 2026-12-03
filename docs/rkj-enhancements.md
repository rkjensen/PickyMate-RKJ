# RKJ development branch

The upstream GUI, gallery, UMAP, session pooling and original ranking remain available.

## Ranking
Select an algorithm in the new dropdown. Shrinkage Mahalanobis uses Ledoit–Wolf
covariance; cosine and kNN are alternatives. Logistic and uncertainty modes
require separate positive and negative reference sets and a disjoint target.
Uncertainty is the absolute decision margin, not a calibrated probability.
No particles are automatically removed by a classifier.

## STAR support (experimental)
Import a STAR file from File > Import Particle List or the existing embedding
import wizard, or pass it to --particle_lists / --embedded_particle_list.
The rlnTomoName must exactly match the open tomogram basename when present.
Centered Angstrom coordinates are mapped using shape/2; legacy coordinates
use the source coordinate pixel size (GUI prompt or --star-coordinate-apix).
Origin shifts are subtracted by default; --star-ignore-shifts disables that.
Use --apix to override the MRC voxel size if necessary. Legacy pixel shifts
assume the same pixel size as the legacy coordinates. Verify both conventions
on a known landmark before production use.

File > Export Confirmed to RELION STAR writes a filtered copy of a single
original STAR input, retaining other blocks, angles, origin shifts, original
class and other columns. A hidden .relion directory stores original snapshots
and UID mapping. Exports reject manual, repositioned or unmapped picks and
mixed-source sets rather than inventing metadata. Keep the entire working
directory including .relion for restart. This is subset export, not yet
a general STAR editor or dataset-wide/multi-species exporter.

## Installation
Install with pip install -e . in a fresh Python 3.11 or 3.12 environment.
Tests: QT_QPA_PLATFORM=offscreen pytest -q

## Remaining work
Validate real RELION 4/5 datasets; dataset-wide export, class assignment,
metadata-linked template scores, membrane geometry features, image-quality
features and scheduler-driven embedding generation. No performance or
scientific benchmark claims are made for the new algorithms.
