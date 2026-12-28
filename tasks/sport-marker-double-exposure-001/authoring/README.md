# Recovering marker identities in double exposures

## Provenance and conditioning

[Capital University of Physical Education and Sports](https://doi.org/10.5281/zenodo.18377667) released the two exercises as part of a larger marker-based and markerless dataset. Both the [Zenodo record](https://zenodo.org/api/records/18377667) and [DataCite entry](https://api.datacite.org/dois/10.5281/zenodo.18377667) list CC BY 4.0. See [NOTICE](../NOTICE). Only the two OptiTrack coordinate exports under `02_marker-based_data/1/` are used. They come from the same participant. The archive description refers to C3D. The actual files in the pinned ZIP are TRC text. The header's DataRate and CameraRate are 120 Hz, its OrigDataRate is 200 Hz, and the supplied frame times agree with 120 Hz. We use the delivered sample sequence and do not assume that every coordinate is a raw independent measurement.

- A uses HighKnees.trc, source Frame# 1932–2253 inclusive.
- B uses JumpingJacks.trc, source Frame# 4172–4493 inclusive.

The first two samples in each interval provide the initial calibration. [rebuild.py](rebuild.py) smooths all source marker coordinates using a temporal Gaussian with standard deviation three samples and radius nine, rotates the measured positions, translates into the center of the grid, and rounds to 4 mm bins. Each trial has a separate randomized permutation of the 39 marker names. The alternating planes, spot profile, grid and addition of two consecutive exposures into a panel are controlled transformations. Original camera images, video, audio and participant metadata are excluded. Labels follow the original named columns through these transformations, using raster order in each requested panel and the exposure index for the sign.

## Why the requested identities are unique

1. The first nonzero pixel in raster order on a black panel is the upper left corner of a spot. Its weight is one, so its intensity fixes the multiplicity. Subtract these copies and repeat. This determines the multiset of 78 centers. Neither their exposure nor their identity is encoded in the spot shape.
2. Each coordinate is observed one or two samples apart, so changes in signed velocity lie on a half-integer grid. The oracle tests candidate peaks in ascending order using integer arithmetic. For each sample, its state retains every marker's latest two observations per axis. Within a panel, each possible first exposure consumes 39 of the 78 centers. The second must use all remaining copies. Only states with identical histories over the retained coordinates and identical unconsumed centers can merge. These have identical possible continuations. Unioning their possible orders per requested panel therefore keeps every feasible answer.
3. At a peak of 1.5, trial A has no remaining state by sample 30, trial B by sample 64. At 2.0 the real tracks provide a witness, and all complete histories agree on all 74 requested panels. The peak is a property of these two selected windows. It is neither assumed nor supplied to solvers.
4. [verify.py](verify.py) independently separates the spot kernel by column and row substitution, then re-renders every pixel. It tests each marker separately, permitting either exposure to use any of the 78 centers. Forward and backward propagation retain only positions compatible with an entire individual track. For each panel the program removes assignment edges outside any perfect matching of 78 marker/exposure pairs to 78 slots, via alternating cycles in a bipartite graph. Iteration leaves one possible identity and exposure per requested center. These are necessary conditions for a global solution, so this independent relaxation, together with the feasible witness, certifies uniqueness.

## Selection and controls

The windows and rotations were selected after exploring several alternatives. In the two retained clips, 295 panels have 78 distinct centers. Of these, 72 still have multiple permitted signed orders after the full sequence. The selected 74 are all panels with distinct centers, multiple permitted signed orders through that panel at the optimum bound and only one after the full sequence. In 17 of them, even the exposure signs admit multiple explanations at that panel. Every requested order resolves with the next panel. Whole unscored histories can still differ.

There are 2,570 pairs of intersecting spot footprints across 320 double exposures, and 25 panels contain coincident centers. A state includes a temporary unused-center set after the first exposure. The largest such search widths, counting both steps within a panel, are 256 in A and 32 in B. These are small enough for exact enumeration. The challenge is repeated association across changing views. The lookahead is short.

| Control | A exact panels of 39 | B exact panels of 35 |
| --- | ---: | ---: |
| Fixed signed IDs | 0 | 0 |
| Greedy joint assignment using the last observed coordinates | 1 | 5 |
| Greedy joint assignment using velocity extrapolation | 9 | 30 |
| Exact history enumeration | 39 | 35 |

The two greedy trackers predict both exposures from their history at the start of a panel, solve a single least-squares assignment of all 78 centers and commit to its result. The velocity control can suffer cascading errors. [controls.json](controls.json) records signed-ID accuracy and the panels needing later evidence to determine exposure signs. A uniform random order has probability 1/78! of passing one panel.

Two fresh GPT-6 Codex contexts each recovered 5,772/5,772 signed IDs and obtained reward 1. Each used local computation without web search, on a shared host with no OS-enforced air gap. These runs support solvability and indicate saturation risk. There is no timed human or Astra result. Earlier single-exposure trials are separate development versions and are excluded from this count.

## Removing one panel of pixel evidence

[omission.py](omission.py) verifies two separate counterfactuals using the original TRC files. Hiding a panel removes only its pixel evidence. Both of its sample times and their projected coordinates stay in the trajectory, with the coordinates free to vary while hidden. The alternating plane schedule, elapsed sample counts, peak criterion and requested panels are unchanged. We keep the other trial intact and test one omission at a time.

| Trial | Hidden unscored panel | Hidden sample times | Scored panel whose signed order changes | Intact prefix ruling out 1.5 |
| --- | ---: | --- | ---: | --- |
| A | 65 | 129 and 130 | 64 | Panels 1–15 |
| B | 110 | 219 and 220 | 109 | Panels 1–32 |

At the preceding scored panel, exchanging two center assignments between exposures leaves the image identical but changes two signed IDs. Small integer edits only at the following hidden panel make the alternative feasible. [omission.json](omission.json) records the edits by sample, ID, axis and grid displacement. The test recomputes the peak over all original sample times for the archived and alternative trajectories. Both achieve 2.0. Independent single-marker trajectory pruning on a fully visible prefix already rejects 1.5, so both are optimal after omission. The examples concern the stated discrete observation model. They make no claim that an alternative is a second physical recording.

The script independently reads the timestamps, named marker columns and coordinates, reconstructs the grid from scalar Gaussian sums and a quaternion rotation, and checks all 37,674 integer coordinates per trial against the generator. The original trajectory reproduces all 320 panels pixel for pixel. Each alternative reproduces exactly 319, differing only at its omitted panel. All centers lie between 3 and 508 inclusive on both axes. Every 7 by 7 spot is complete. Accumulation in 32-bit integers gives peak intensities 195 in A and 162 in B, unchanged in the alternatives. No 8-bit clipping is needed.

## Reproduce

From the task root with Python 3.12, NumPy 2.3.5, SciPy 1.18.1 and Pillow 13.0.0, the two asset-only solutions can be compared with the source labels.

```sh
python -B solution/solve.py environment/assets result.json
python -B authoring/verify.py environment/assets > independent.json
cmp result.json tests/gt.json
cmp independent.json tests/gt.json
```

For source reconstruction, extract only the two TRC files from the [published coordinate archive](https://zenodo.org/records/18377667/files/02_marker_based_data.zip). The publisher lists MD5 b86d930761d3cd85105376559f6e1880 for the full ZIP. The local checks used byte ranges covering the central directory and both entries and checked each entry's CRC32, without computing a full-archive digest. The scripts verify SHA-256 for each extracted file. The following commands assume a local ZIP and a fresh output directory. Both source paths are case-sensitive. Leave Python assertions enabled.

```sh
unzip -j 02_marker_based_data.zip \
  '02_marker-based_data/1/HighKnees.trc' \
  '02_marker-based_data/1/JumpingJacks.trc' -d trc
python -B authoring/rebuild.py trc new/assets
cmp new/derived.json tests/gt.json
diff -qr new/assets environment/assets
python -B authoring/controls.py > controls-replay.json
cmp controls-replay.json authoring/controls.json
python -B authoring/omission.py trc > omission-replay.json
cmp omission-replay.json authoring/omission.json
```
