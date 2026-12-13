# Positive-loss empirical local minima for planar ReLU networks with a linear skip

Yitzchak Shmalo

Zimmermann, Grillo, Balakin and Loho proved that a one-hidden-layer ReLU network with a linear skip, trained on the Gaussian population loss against a planar teacher, has no spurious local minima with nonnegative output weights once the student is at least as wide as the teacher, and asked whether positive-loss empirical local minima can be ruled out without a fixed-radius stability assumption. For every planar teacher with three distinct feature lines and positive output weights, almost surely, for every large enough Gaussian sample, the width-three empirical loss has a local minimum of positive loss with all three output weights positive. The minimum comes from a width-two empirical fit by replicating a unit whose zero line contains no sample point; replication of such units is due to Fukumizu, Yamaguchi, Mototake and Tanaka and to Wu, Şimşek and Ged, and the new step is that a width-two fit always has such a unit for large Gaussian samples.

Current version on Zenodo: https://doi.org/10.5281/zenodo.25159512

## Files

- `positive-loss-empirical-local-minima-for-planar-relu-networks-with-a-linear-skip.tex`, `positive-loss-empirical-local-minima-for-planar-relu-networks-with-a-linear-skip.pdf`: the paper.
- `check.py`: for fixed teachers and seeded Gaussian samples, finds width-two fits whose activation signs are fixed on the sample, replicates one unit, and checks by random perturbations that the resulting width-three parameter, with three positive output weights and positive loss, is not improved nearby; output in `CHECK.log` (run as `python3 check.py`).

The script needs only Python 3 and its standard library. The checks illustrate the theorem on explicit samples; the proof does not depend on them.
