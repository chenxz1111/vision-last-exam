# Reconnect the charged tracks

Several recorded particle collisions have been pooled. Three independent displays show the directions of the initial tangent, the chord joining the two track positions, and the terminal tangent. The reconstructed trajectories need not be perfect helices. Use the acceptance rule below as the complete model for determining what can be inferred from these displays.

The three 2048 by 2048 grayscale PNGs /workspace/entry.png, /workspace/chord.png and /workspace/exit.png each contain 854 distinct spot centers. Each center contributes an outer product of the weights [1,2,3,4,5,4,3,2,1] with themselves, centered on that pixel. Contributions add on zero background without clipping. Columns wrap cyclically, rows do not. Every footprint fits vertically. Use zero-based columns x from left to right and rows y from top to bottom. Number the centers in each displayed image independently from 1, by increasing y with ties broken by increasing x. These numbers never change when correcting an orientation.

For each display there is one common wiring setting [s,r] with s either +1 or -1 and sector r an integer from 0 to 63. Entry uses [+1,0]. For a displayed center, the corrected column is u = (s * (x - 32*r)) modulo 2048 with values 0 through 2047. Its azimuth is 2*pi*(u-1024)/2048 radians and its pseudorapidity is 6*(1024-y)/2048.

Write the three corrected pairs (azimuth, pseudorapidity) of a candidate triple as (a,h) for entry, (b,g) for chord and (c,k) for exit. Let wrap reduce an angle to [-pi,pi). Put d = wrap(c-a)/2. A triple passes only when all four tests hold.

* 0.01 < abs(d) < 1.4
* abs(wrap(b-a-d)) < 0.03
* abs(k-h) < 0.06
* abs(g - asinh(sinh((h+k)/2) * d/sin(d))) < 0.03

All inequalities are strict and use unrounded quantities. For a passing triple the charge sign is +1 when d is negative, and -1 otherwise.

A complete reconstruction uses every center of every display exactly once in passing triples under a single pair of wiring settings. Exactly one pair of settings admits any complete reconstruction. Report these settings and the union of all triples that occur in at least one complete reconstruction. Do not include merely local matches.

Write /workspace/answer.json as a UTF-8 JSON object with exactly three keys. The values of "chord" and "exit" are their respective [s,r] pairs. The value of "triples" is an array of [entry number, chord number, charge sign times exit number] rows in strictly increasing lexicographic order on these three signed integers, without duplicates. Use integer literals only. Use a regular file at most 65536 bytes, without a byte order mark. Invalid JSON, duplicate or extra keys, symlinks, floats, exponents, booleans, strings in place of integers, nulls and non-finite numbers receive zero. Only an exact full answer earns 1.
