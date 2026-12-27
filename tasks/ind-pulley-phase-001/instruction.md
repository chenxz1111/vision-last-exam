A mechanic turns a five-lug wheel hub by hand in `/workspace/input.mp4` (852 × 480, 30 fps, stereo at 48 kHz). Fit the observed acoustic pulse train to the rotation of the wheel hub. Estimate a common audio/video time shift and effective number of detected pulses per revolution across the five strokes. Also report each stroke's direction viewed from the lug face, pulse count, first-pulse lug phase and mean speed.

This protocol defines measurements on the recording. The fit does not identify a defective part or establish that a particular sound was caused by a fault. The camera is oblique. The technician's hands intermittently cover parts of the rotating face.

### Acoustic events

Work on these half-open audio intervals in file time.

| Stroke | Start in seconds | End in seconds |
|---|---:|---:|
| W1 | 0.160 | 0.460 |
| W2 | 2.350 | 2.650 |
| W3 | 4.420 | 4.720 |
| W4 | 6.220 | 6.520 |
| W5 | 10.160 | 10.460 |

Decode with FFmpeg as 48 kHz mono float32 (`-ac 1 -ar 48000 -f f32le`), starting at the first decoded sample. Take the first 633600 samples and compute in float64. Apply a fourth-order Butterworth bandpass with edges at 1500 and 9000 Hz using SciPy's `butter` with SOS output and `sosfiltfilt` with defaults. Form RMS values in consecutive nonoverlapping blocks of 24 samples starting at sample 0. Smooth by convolution with the symmetric seven-point Hann window divided by its sum using `same` mode.

For each stroke, run SciPy's `find_peaks` on the **whole** smoothed sequence with distance 26 blocks and prominence at least 12% of the largest smoothed value in that stroke. Retain only peaks inside its interval. Block number i is at time i / 2000 seconds. Use every retained peak in time order.

### Angular measurement

Use the five dark circular recesses between the wheel studs. Measure clockwise from 12 o'clock in a rectified view, modulo 72°. The following geometric calibration approximates the image of that ring and carries no orientation measurements. Each row gives a zero-based frame number, center (x,y), and the three entries (a,b,c) of the symmetric map [[a,b],[b,c]]. Linearly interpolate each parameter by frame number within each stroke.

```text
stroke   frame    x   y    a   b   c
W1          0   371 245   90  16  95
W1          5   375 245   90  16  95
W1         20   378 239   89  16  93
W2         64   383 237   87  15  92
W2         70   383 245   87  15  92
W2         75   380 254   85  15  90
W2         78   380 262   84  15  89
W2         82   367 282   80  16  84
W2         86   364 287   79  16  84
W3        127   353 288   78  13  83
W3        147   359 294   78  13  83
W4        179   367 283   79  13  83
W4        205   371 273   79  13  83
W5        295   393 273   79  15  87
W5        308   394 269   80  15  86
W5        322   395 272   81  15  85
```

Use FFmpeg's decoded 8-bit YUV420P planes without color conversion. Integer image coordinates identify pixel centers with (0,0) at top left. At integer (u,v), define darkness as the positive part of the mean luma in the centered 31 × 31 square minus the mean in the centered 9 × 9 square. Set darkness to zero where the Cr plane at (floor(u/2),floor(v/2)) exceeds 145 to reduce hand interference.

At each frame, score every angle h from 0° through 71.5° in 0.5° steps. For each j from 0 through 4, form t = h + 72° j. Multiply the column vector (sin t, −cos t) by the symmetric map and add the center. Round the two resulting coordinates to the nearest 1/256 pixel with ties to even. Sum the bilinearly interpolated darkness at the five resulting points. The maximizing h measures the recess phase. Unwrap the resulting sequence separately for each stroke by taking the smallest signed increment between neighboring frames modulo 72°. Frame n is at n / 30 seconds.

### Joint fit

Let s be a common integer shift from −5 to +5 frames. At each retained acoustic peak t, linearly interpolate the unwrapped recess phase at frame position 30t + s. Denote the resulting angle by θ(w,k) for stroke w and peak number k starting at 0. The direction sign d(w) is +1 for a positive last-minus-first displacement and −1 for a negative one.

Find the shift s and positive integer order q that minimize the following loss. For each stroke compute the population variance of θ(w,k) − d(w) k 360° / q over its peaks. Average the five variances with equal weight. This allows an independent initial phase in each stroke.

For this minimizing pair, report the following quantities.

- `direction` is `"clockwise"` for positive displacement or `"counterclockwise"` for negative displacement.
- `peaks` counts the retained peaks including both endpoints.
- `first_lug_phase_deg` uses the midpoint between adjacent recesses as a proxy for the lug axis. Add 36° to the first interpolated recess phase, round to the nearest integer degree, then reduce modulo 72 into [0,72).
- `rpm` is the absolute last-minus-first angular displacement in degrees divided by six times the elapsed seconds between those peaks, rounded to the nearest integer.

Round output quantities with half ties toward positive infinity. Write one UTF-8 JSON object of at most 16384 bytes to the regular file `/workspace/answer.json`. The only top-level keys are `frame_shift`, `effective_order` and `strokes`. The first two values are the integers s and q. The last value is an object keyed by W1 through W5, each containing exactly the four fields listed above. Use JSON integer literals for all numbers. Duplicate keys, extra fields and nonstandard JSON are invalid. All fields must match for reward 1.
