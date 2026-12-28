# Double-exposure motion capture

Two exercise trials, A and B, each contain 39 reflective markers. A display combines two successive projections in the same ink. Recover **both the identity and the exposure** of every spot in the requested panels. The projections use measured, smoothed motion-capture tracks. Marker IDs are shuffled independently for each trial and stay fixed within it. Use only the supplied records in `/workspace/`.

## Reading the displays

`A_start.csv` gives each marker's integer ID from 1 through 39 and its integer grid coordinates (X, Y, Z) at sample times −1 and 0. Files `A01.png` through `A10.png`, in order, show panels 1 through 160. Each page contains four rows of four 512 by 512 panels with no gutters, read left to right and then top to bottom. File `A_panels.csv` lists the panels to report in its single column below the header. Trial B follows the same conventions with B filenames.

Panel p adds the first exposure at sample time 2p−1 and the second at time 2p. Within each panel the top left pixel is (0, 0), columns increase to the right and rows increase downward. At successive **sample times** starting with 1, the (column, row) coordinates of every marker center cycle as **(X, Y), (Y, Z), (Z, X)**. The cycle runs continuously through all pages. Samples are equally spaced at 120 Hz and all axes use the same fixed grid with a pitch of 4 mm.

Each marker contributes one 7 by 7 spot in each exposure, centered on an integer pixel. On either axis the weights at offsets −3 through 3 are 1, 3, 6, 9, 6, 3, 1. Its contribution at a pixel is the product of the two weights, zero outside this square. The 8-bit grayscale images record the raw sum of all 78 spots per panel with a black background, no clipping and all spots fully in their panels. Overlaps, including coincident centers, are possible. In each **requested** panel all 78 centers are distinct.

## Motion calibration

Use signed velocity in grid cells per sample. For a marker and one axis, include the starting samples and compute the average velocity from each observation of that axis to its next observation. Use the actual elapsed number of samples. Measure the absolute change between each consecutive pair of these velocities.

Each trial was selected so the recorded identities and exposures minimize the **largest** such change anywhere in that trial, across all markers, all axes and all observation times. Each trial has its own optimum. All minimizing histories agree on the requested panels, even if they differ elsewhere. Use only observed coordinates. No interpolated points are required.

## Answer and scoring

Write `/workspace/answer.json` as a regular file of at most 65,536 bytes, encoded as UTF-8 without a byte order mark. Symbolic links are invalid. Submit a JSON object with exactly the keys `A` and `B`. Each value must be an array in the order of that trial's requested panels. Each entry must be an array of 78 signed marker IDs, in order of increasing **row of the center**, breaking ties by increasing column. Use a positive ID for a first-exposure spot and a negative ID for a second-exposure spot. Each entry must use every ID from 1 through 39 once with each sign.

Only JSON integer literals are valid for IDs. Duplicate keys, extra keys, changes to the key strings, booleans, strings in place of numbers, nulls, decimal or exponent notation and non-finite values are invalid. The reward is 1 only for a complete exact match, otherwise 0, including for missing and malformed answers.
