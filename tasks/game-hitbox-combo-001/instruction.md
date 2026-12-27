You are given **1 reference button-layout map** and **8 silent, fixed-camera 60 fps overhead handcam clips** (`710×310`, uniform duration `3.60 s` each, audio removed, gameplay and HUD cropped out) of a fighting-game player executing official combo trials on an all-button **HitBox** leverless arcade controller (no button LEDs):

- **Reference button map**: `/workspace/hitbox_button_map.png`
  - Left directional cluster: `←`, `↓`, `→` (top arc) and bottom thumb jump button `↑`, plus the lower-right `DASH` thumb button.
  - Right action cluster (2×4): Top row left-to-right `L`, `M`, `H`, `[unassigned]`; bottom row left-to-right `S1`, `S2`, `T`, `[unassigned]`.
- **8 blind silent handcam clips**: `/workspace/combo_01.mp4` through `/workspace/combo_08.mp4`

Each of the 8 clips is an excerpt from **one distinct** combo trial from the **12 candidate combo recipes (`R01`–`R12`)** listed below (**8 recipes match one clip each bijectively, and 4 recipes are distractors not present in the 8 clips**).

**Notation:**

- `L`, `M`, `H`, `S1`, `S2`, `T`: the labeled right-hand action buttons on `hitbox_button_map.png`.
- `←`, `↓`, `→`: directional buttons held simultaneously with an attack (e.g., `↓ + L` holds `↓` while pressing `L`).
- `(AIR)` / `IN AIR`: executed airborne after jumping with the thumb `↑` button.
- `↳`: chained follow-up press after the preceding special move.
- `ATTACK`: follow-up attack press (`L`, `M`, or `H`).
- `SUPER 1`: simultaneous `S1 + L/M/H` super input.

**Candidate Combo Recipes (`R01`–`R12`):**

- **`R01`**: `L` → `M` → `H` → `S1` → `↳ S1`
- **`R02`**: `L` → `M` → `H` → `↓ + H` → `L (AIR)` → `M (AIR)` → `H (AIR)` → `S2 (AIR)`
- **`R03`**: `L` → `L` → `M` → `H` → `↓ + T`
- **`R04`**: `L` → `M` → `H` → `→ + S1` → `↳ ATTACK`
- **`R05`**: `↓ + L` → `↓ + L` → `↓ + M` → `↓ + S2` → `→ + S1` → `↳ ATTACK` → `↓ + S2`
- **`R06`**: `← + H` → `→ + S1` → `↳ S1` → `↳ S1`
- **`R07`**: `→ + S1` → `↳ ATTACK` → `→ + S2` → `S1 (AIR)` → `S2 (AIR)`
- **`R08`**: `↓ + H` → `H (AIR)` → `S1 (AIR)` → `S2 (AIR)`
- **`R09`**: `↓ + L` → `↓ + L` → `↓ + M` → `↓ + S2`
- **`R10`**: `L` → `M` → `H` → `S1` → `↳ → + S1`
- **`R11`**: `IN AIR:` `M` → `H` → `S1` → `S2`
- **`R12`**: `M` → `H` → `↓ + H` → `M (AIR)` → `H (AIR)` → `S1 (AIR)` → `SUPER 1 (AIR)`

**Match by visible gestures**

Hand position is a proxy for button use. The clips can start mid-combo and include recovery motions. A fingertip covering a key does not establish switch closure. To resolve imperfect observations, find the one-to-one assignment with the fewest total disagreements under the following rule.

Use `L` and `S1` as the two action markers and track `↑`, `↓` and `→` for context. Use the camera's coordinates even when the player's character faces the other way.

* In each video use integer pixel coordinates from the upper left, starting at zero. The centers of `L`, `S1`, `↑`, `↓`, `→` are respectively (381,102), (377,158), (361,225), (280,102), (330,126). Use a closed disk of radius 12 pixels at each center, except radius 15 at the larger `↑` button.
* Decode the native 8-bit YUV420p frames in display order. Count a pixel (x,y) as warm when Cr minus Cb is at least 12, using the chroma samples at (floor(x/2), floor(y/2)) and signed arithmetic. A button is covered when at least three quarters of its disk's pixels are warm. For each sliding window of three consecutive frames, mark a button active if covered in all three. Each window is one observation.
* For each recipe, take one observation per move, including its simultaneous buttons. Insert one separate `↑` observation immediately before the first airborne move, including when the recipe starts in air. Treat `SUPER 1` as `S1 + L` for this comparison. Do not infer buttons for the unspecified `ATTACK`. Keep only the five tracked buttons. Directions apply only where specified.

Compute the same six fields on both observation sequences. An observation has a marker when either `L` or `S1` is active.

1. Was `S1` ever active?
2. Was `L` active alone among the two markers at the first observation with a marker?
3. Was `↑` active at or before the last observation with a marker?
4. Was `↓` active at or before the first observation with a marker?
5. Was `→` active together with `S1` at the first `S1` observation, only at a later `S1` observation, or never? Use “never” if `S1` was absent.
6. Were `L` and `S1` ever active together?

Each differing field costs one, including the three-way field. Sum over all eight clips. Use the global minimum even when a clip has several equally close recipes.

Write a JSON file to `/workspace/answer.json` mapping each clip `combo_01` through `combo_08` to its unique recipe ID (`R01`–`R12`):

```json
{
  "matches": {
    "combo_01": "R01",
    "combo_02": "R02",
    "combo_03": "R03",
    "combo_04": "R04",
    "combo_05": "R05",
    "combo_06": "R06",
    "combo_07": "R07",
    "combo_08": "R08"
  }
}
```

Requirements:

- Every key `combo_01` through `combo_08` must be present and map to a **distinct** recipe ID in `R01`–`R12` (no duplicate recipe IDs).
- Binary pass/fail (`1` or `0`): reward is `1` if and only if **all 8 out of 8** clips match the recipe ID in the minimum-cost assignment.
