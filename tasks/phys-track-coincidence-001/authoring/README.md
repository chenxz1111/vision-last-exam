# Calibrating and matching charged tracks

## Data and construction

The source is Thomas McCauley (2016), [CERN Open Data record 619](https://opendata.cern.ch/record/619), Jet.ig, DOI [10.7483/OPENDATA.CMS.VX5Q.36BB](https://doi.org/10.7483/OPENDATA.CMS.VX5Q.36BB). [CMS specifies CC0](https://opendata.cern.ch/docs/cms-completes-2010-2011-pp-data). The file contains reconstructed CMS proton collision events. Its size is 1,614,085 bytes, its published Adler-32 is 440a02de and its SHA-256 is 7da8b85abcc35a955956b4ffdc66e34d5566d1d8900edfcb3cbb9282efbd1710.

Run these commands from the task root with Python 3.11 or newer, NumPy, Pillow and SciPy, with assertions enabled. Supply the file locally for offline use. The rebuild target must be new.

```sh
curl -fL 'https://opendata.cern.ch/record/619/files/Jet.ig?download=1' -o Jet.ig
python authoring/rebuild.py Jet.ig reproduced
diff -r environment/assets reproduced
python authoring/certify.py Jet.ig
python solution/solve.py environment/assets reconstructed.json
```

The rebuild script verifies the exact 915,187-byte prefix and the CRC of each consumed ZIP member. The first 14 events of Run 160578 have 861 TrackExtras associations. For each reconstructed track use the two direction vectors and the displacement between the two positions in Extras_V1. Tracks_V3 supplies the associated reconstructed charge. Convert each vector to azimuth and asinh(z/horizontal length). Round the coordinates onto the displayed grid with half ties to even. Retain the 854 cases with footprints inside the display, agreement with the charge sign and the stated compatibility cuts at this resolution. All retained centers are distinct within each display. The wiring, pooling and triangular footprints are controlled display transformations. The pictures do not represent a single collision or raw tracker hits.

## Physical model and scope

For an ideal helix the transverse tangent turns through twice the angle from its initial direction to the transverse chord. The ratio of transverse chord length to arc length is sin(d)/d, so the longitudinal slope measured along the projected chord is larger in magnitude by the reciprocal of that factor. The benchmark approximates the mean tangent pseudorapidity by the average of the endpoint pseudorapidities. The cuts allow deviations from the ideal helix. They define this puzzle, not a detector calibration or a measurement of track purity. The input resolution, pooled sample and acceptance widths were selected after exploring alternatives.

The recorded charge and association give an independent complete matching. The requested union is a property of the declared observations and acceptance model. Additional supported triples need not have occurred in a physical collision.

## Exactness and alternatives

The outer-product spot is separable. Its horizontal kernel is the convolution of two length-five boxes. It is invertible on a periodic row of length 2048 because 5 and 2048 are coprime. Removing whole footprints from the earliest remaining row recovers every center. Integer checks reject any rounding error that fails to reproduce the complete image. The solution starts with all 16,384 wiring pairs and rejects a pair only if an entry has no admissible triple. One setting survives and admits the archive matching.

Of 3,474 locally admissible triples, 1,811 occur in at least one cover. The reference solver maximizes the number of previously unseen members in each cover. A zero optimum means that none can be added. The second check in certify.py recomputes the local triples from the archive using a cosine test, then verifies the entire output without floating-point integer programming. First it propagates singleton choices. For every unclaimed triple it tests the forced choice and rejects it only when every explored branch proves a contradiction. Unfinished branches never prove exclusion. A depth of five after earlier eliminations suffices here. For positive witnesses it fills intact groups with their original archived matching and searches the remaining unmatched spots. It checks support for all reported triples.

749 entries have multiple local candidates. Only 467 have multiple globally supported triples, and 155 admit both possible signs. Choosing the lowest sum of squared residuals normalized by the three acceptance widths independently at every entry selects 27 globally impossible triples and covers only 818 distinct chords and 810 exits. Outputting the recorded matching alone would also be incomplete.
