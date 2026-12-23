# Methods: what the pictures show and how the numbers are made

This is for the researcher reading the results: what every circle and cross means, how each number is
found, which statistics are run, and which one to report. Settings named in `code` are in `configs/`
(sizes in µm, so they carry across objectives).

## 1. The marks in the review pictures

Default look (change it with **Markers…** in the review window; the key under each tab follows it):

| mark | meaning |
|---|---|
| yellow circle | MIC (micronucleus) the program counted in that cell |
| yellow dashed line | MAC (macronucleus) outline |
| red cross | mitotic MIC: the channel 3 check says this "EB" is really a dividing micronucleus |
| blue cross | EB (your mark) |
| magenta line | cell outline |
| yellow line around an EB | FIJIDTAcc's selection on the measured slice (dashed on the other slices) |
| blue line around an EB | the selection you fixed in review |
| yellow square | the slice FIJIDTAcc measured |
| overview numbers | green = Good, red = Bad, yellow = saturated (your call if reviewed, else FIJIDTAcc's) |

Every image picture has an intensity bar ("Intensity (a.u.)", the display range) and a µm scale bar.
Pictures are only for looking: nothing drawn changes what FIJIDTAcc measured.

## 2. How each part is found

**EB measurement (FIJIDTAcc).** Unchanged from the published macro: on the EB's best slice within the z
search range (9 µm), derivative threshold analysis (DTA) along 8 lines (every 45°)
from the EB centre finds where the intensity falls fastest; the mean of those points is the threshold,
the selection is the connected area above it, split by watershed when it touches a neighbour. Good /
Bad / Saturated is FIJIDTAcc's own rule. The Python engine gives the same table as Fiji (golden test).

**MIC check (channel 3).** For each EB, the mean of channel 3 inside FIJIDTAcc's selection on its own
slice is divided by the median of the surrounding box (`ratio`). At or above the cutoff, the spot is
a mitotic micronucleus (α-pH3S10 signal), not an EB, so the EB becomes Bad. The ratio is shown on every
EB row so you can overrule it (**MIC / not MIC**).

**Cell outlines.** The DAPI mean projection, background removed and log-stretched so the faint
cytoplasm shows, is thresholded at 0.8 of the way from background to Otsu's threshold. Touching cells
are split by a watershed seeded at the MACs (a mating pair counts as two cells). Cells cut by the image
edge, with no MAC, with 2+ MACs, or unusually large or small are flagged and left out of EBs per cell
unless you keep them in review.

**MACs.** Bright DAPI blobs larger than `mac_min_um2` (30 µm²).

**MICs.** A MIC is a small round spot on the MAC's edge, brighter than the MAC around it. A difference
of Gaussians (0.4 µm minus 1.2 µm) makes spot-sized things stand out and flattens the MAC's smooth body.
Within 1.5 µm of each MAC, the spot heights are divided by the MAC's brightness. The brightest spot is
counted as the MIC when it is at least 1.35× the MAC's own texture (the median of its other spots,
leaving out the two highest). No second spot is guessed: a dividing MIC (two spots) is set by hand. A
spot within 1 µm of an EB mark is not counted. Checked by eye on 30 of 30 MACs in the three test images.

**EBs over a MAC.** An EB mark that sits on a MAC is flagged "over MAC" with its distance to the MAC
edge. It is never removed: you decide in review.

## 3. The hand review

* **Quality review** (G / B / S = saturated) and **selection review** (ok / new threshold / redrawn) per EB; **keep /
  exclude**, outline, MAC and MIC counts per cell.
* Final EB call: your G/B/S if you gave one; else Bad if you said MIC; else FIJIDTAcc's call (before the
  MIC check if you said "not MIC"). A fixed selection replaces FIJIDTAcc's area (`Final Area`).
* **Sample:** a random sample (default 300 EBs) spread evenly over the groups (strain / replicate),
  at most 10 per image, seeded so it can be repeated.
* **Audit log** (`review/audit_log.csv`): every change with reviewer, time, old and new value. Nothing
  is overwritten; FIJIDTAcc's tables stay as they were.
* `results/reviewed_results.csv` (every EB with its review and final call) and
  `results/reviewed_cells.csv` (every cell with final counts) are what the statistics read.

## 4. Statistics

Every strain is compared with the control (SB210). All tests use the reviewed calls.

**Why cells matter.** EBs of one cell share that cell's state, so they are not independent. Treating
200 EBs from 40 cells as 200 independent points makes p-values too small. Testing many strains against
one control without a correction also inflates false positives.

**Main result: mixed model** (R, glmmTMB + emmeans). EB size is positive and right-skewed, so a Gamma
model with log link: `Area ~ strain + (1 | cell)`. The cell random effect lets EBs of one cell be alike.
Imaging date and image can be added as random effects. Each strain vs the control is a ratio of means
(1.5 = 50% larger EBs) with a 95% interval and a Dunnett-adjusted p-value. EBs per cell (cells with no
EB count as 0) use a negative binomial model with the image as random effect. Model checks (simulated
residuals) are in `diagnostics.png`; read them before trusting the p-values.

**Classic tests** (for comparison, and because readers know them), each strain vs the control,
Holm-corrected across strains:

* **Welch t-test**: compares means, no equal-variance assumption. Sensitive to the long right tail of
  EB sizes.
* **Mann-Whitney U**: compares ranks (is a random EB of one strain usually larger?); no normality needed.

Each is run two ways. *Per EB*: every EB a point; shown for completeness, p too small when cells hold
several EBs. *Per cell*: the mean of each cell's EBs, one point per cell; honest about clustering, and
the one shown in the animation. EBs per cell get both tests on the count per cell.

**Which to report.** The mixed model. If it and the per-cell classic tests agree, the result is
robust; if only the per-EB tests are significant, the effect is likely a few cells with many EBs.

**The animation** (`results/stats/<measure>/<measure>.gif`, `ebs_per_cell.gif`). Each dot is one Good
EB (or one cell). They start sorted into a bin per strain (n above each bin), then drop to their value.
Then the median (thick line) and middle half (box, 25-75%) appear with the p-values vs the control:
mixed model (Dunnett), t-test and Mann-Whitney U on cell means (Holm). Above 400 EBs per strain a random
400 are drawn; the statistics always use all.

**Still graphs** (`results/stats/<measure>_raw/graphs/`, or **Save graphs…** in Compare groups): the
strip plot with the same p-values, and a histogram per strain (same bins, y = % of that strain's EBs or
cells, dashed line = median). Each is saved as a 300 dpi PNG and an editable SVG.

### The mixed model, line by line

The reviewer's R code and what ebmn feeds it. `ebs.csv` (written next to the results) has one row per
Good EB that sits in a cell:

| group | image_id | cell_id | value | batch |
|---|---|---|---|---|
| SB210 | 20210501_SB210_pos_0 | 20210501_SB210_pos_0:3 | 1.12 | 20210501 |

```r
df$group <- relevel(factor(df$group), ref = "SB210")  # strain; SB210 is the baseline every strain is compared to
model <- glmmTMB(value ~ group + (1 | cell_id),        # EB area = strain effect + a shift shared by EBs of one cell
                 family = Gamma(link = "log"), data = df)  # positive, right-skewed; effects multiply
emmeans(model, trt.vs.ctrl ~ group, type = "response")  # each strain / SB210 as a ratio, Dunnett-adjusted p
```

`cell_id` is `image:cell` because cell numbers restart in every image (cell 3 of two images are two
cells). The log link means the model works on log(area), so strain effects are ratios: a ratio of 1.5
is 50% larger EBs than SB210. `(1 | cell_id)` gives every cell its own small up-or-down shift, so 8
EBs from one cell count as related rather than as 8 independent pieces of evidence.

## 5. Files

| file | what |
|---|---|
| `results/all_results.csv` | FIJIDTAcc's tables, every image |
| `results/reviewed_results.csv` | the same with your review and final call |
| `results/all_cells.csv`, `reviewed_cells.csv` | one row per cell (EBs, MACs, MICs, flags, review) |
| `images/<image>/nuclei.csv` | every MAC and MIC found |
| `review/audit_log.csv` | every review change |
| `results/stats/<measure>_raw/report.md` | all tests in one page; `classic_tests.csv`; the GIFs; `graphs/` (PNG + SVG) |
| `results/stats/<measure>_raw/mixed_model/` | model tables, `diagnostics.png`, its own report |
