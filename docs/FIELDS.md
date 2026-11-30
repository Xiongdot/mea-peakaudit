# Field definitions of the frozen tables

Tables are in `results/frozen/<folder>/`; `round8`, `round9` and `round10` are successive rounds of analysis and
`paper` holds the plotting inputs made for the manuscript figures. The columns of the tables behind the main figures
and tables are defined here. Columns of the remaining tables carry the same names with the same meaning; each analysis
script describes its own outputs in its header, and the `*_log.txt` files are the console output of the run that
wrote the tables next to them.

Conventions used throughout:

- **electrode assignment** (`swap`, `half`, `role`): the active electrodes of a well are split into two alternating
  sets. One set locates events and peaks, the other is held out; `0` and `1` are the two ways of assigning the roles.
- **sigma_ms**: standard deviation of the Gaussian that smooths the pooled count (the "filter width").
- **late peak**: a detected peak 300 ms or more after the start of its event.
- **O / E**: number of peaks the detector reports inside the events / number expected from the single-rise reference
  (mean of the model draws); `lo` and `hi` are the 2.5 % and 97.5 % quantiles of the draws.
- **yes / no / abstain**: a decision "there is a common rise inside the events beyond one rise and fall".

## Same-well comparison (Fig. 1, Results A, Table S6)

`round10/v_paired_robust.csv`: one row per hPSC well and choice of electrodes.

| Column | Meaning |
|---|---|
| `group` | `gabazine` or `vehicle` |
| `unit` | well of the hPSC plate |
| `choice` | which electrodes: `round 9 (12 evenly spaced)` = twelve electrodes evenly spaced over those active before the drug (the choice used in the paper; the label is the name it had when first run); `all active, up to 16`; `random 12 #k` = the k-th of 24 random choices of twelve |
| `electrodes` | number of electrodes used (the same before and after) |
| `starts pre`, `starts post` | network events per minute before / after the drug, mean of the two assignments |
| `O 20 ms pre`, `O 20 ms post`, `O 40 ms ...` | detected peaks inside events per minute at that filter width, mean of the two assignments |
| `E 20 ms pre`, ... | expected peaks per minute from the single-rise reference (100 draws) |
| `s per start pre`, `s per start post` | seconds of event time per start |

The ratios of the paper are post / pre of `starts`, `O 20 ms` and `E 20 ms`.

`paper/paired_merge_gap.csv`: one row per gabazine well and merge gap. `merge_s` gap in seconds below which bouts are
joined; `starts_pre`, `starts_post` events per minute; `peaks_pre`, `peaks_post` detected peaks inside events per
minute at 20 ms; `starts_ratio`, `peaks_ratio` post / pre.

## Thinning control and roughness (Fig. 2)

`round9/t_thinning_wells.csv`: one row per well, filter width and retained share; first 900 s of each recording.

| Column | Meaning |
|---|---|
| `group`, `day`, `well` | plate (DIV17 or DIV18), treatment, well |
| `q` | share of spikes kept |
| `windows` | number of events, mean of the two assignments |
| `full` | peaks inside the events with all spikes, mean of the two assignments |
| `scaled` | the same after multiplying the smoothed count by `q` (deterministic) |
| `random` | the same after keeping each spike with probability `q`, mean of five deletions |

`round10/v_crosstime.csv`: one row per well and half of the recording time (`time` 0 = first 450 s, 1 = second).

| Column | Meaning |
|---|---|
| `plate`, `unit`, `group` | plate (1 = DIV17, 2 = DIV18), well, treatment |
| `rough` | roughness of the raw 10-ms counts inside the late part of events: sum over electrodes and neighbouring bins of the squared difference, divided by the sum of the two counts (1 for independent Poisson counts) |
| `rate` | mean pooled count per bin in the late part of events |
| `phi private`, `phi0` | dispersion of the pooled count (variance over mean), from the fluctuations private to each electrode at the filter width / at 10 ms around each electrode's slow envelope |
| `O`, `E` | late peaks detected / expected from the single-rise reference, 20 ms, mean of the two assignments |
| `Oq` | late peaks after keeping each spike with probability 0.5, mean of twelve deletions |
| `fold` | `Oq / O` |
| `ln O/E` | natural logarithm of `O / E` |

`round10/v_crosstime_tampere.csv` has the same columns for the hPSC and rat baseline wells.

## Calibration of single recordings (Fig. 3, census)

`round10/k_calibration_r10.csv`: one row per recording, electrode assignment and filter width (113 recordings). The
same columns are written by `python -m netresp.calibrate` into `calibration.csv`.

| Column | Meaning |
|---|---|
| `group`, `unit`, `swap`, `minutes` | preparation and condition, well, electrode assignment, recorded minutes |
| `electrodes`, `events`, `starts per min` | electrodes of the locating set, events found on it, events per minute |
| `status` | `ok`, or why the row was not scored (for example fewer than the minimum number of events) |
| `event length (s)`, `long events`, `active time (s)` | median event length, events of 0.6 s or more, summed event time |
| `count per bin` | median over events of the mean pooled count per 10-ms bin |
| `phi0`, `phi matched`, `phi private` | dispersion of the pooled count (variance over mean): at 10 ms around each electrode's slow envelope; at the width of the filter; from the fluctuations private to each electrode, obtained by regressing every electrode's smoothed count on that of the others (the one used) |
| `O`, `O late` | detected peaks inside events, all and late |
| `E`, `E lo`, `E hi`, `E late`, `E late lo`, `E late hi` | single-rise reference: mean and 95 % band of the draws |
| `one hump: late` | statement for late peaks against the single-rise reference: `more`, `fewer`, `as expected`, `not scorable` |
| `E phi0`, `E matched` | the same expectation with the other two dispersions (sensitivity) |
| `O segments`, `O segments late`, `E native ...`, `native: late` | reference built from whole electrode traces of matched other events, and its statement |
| `native self-check O late`, `native self-check E late`, `native self-check: late` | the native reference applied to one of its own surrogates; when this is stated `more` or `fewer` the native statement is withheld |
| `O thin ...`, `E thin ...`, `thinned: late` | observation and single-rise reference after keeping a quarter of the spikes; band of single draws |
| `E thin late (unit)`, `... lo (unit)`, `... hi (unit)`, `thin SD parent`, `thin SD thinning`, `thinned (unit): late` | the thinned reference with a band for the mean of 20 thinnings, its two variance components and its statement |
| `readout contrast` | held-out electrodes: mean smoothed count at the late peaks minus the mean at the trough between each late peak and the peak before it (peaks and troughs chosen on the locating set), divided by the mean inside the events (`readout level`); `readout difference` is the numerator |
| `readout pairs` | number of peak-trough pairs |
| `readout hump`, `readout hump lo`, `readout hump hi` | the same contrast for draws of the single-rise model of the held-out electrodes: mean and 95 % band |
| `readout other event`, `readout other lo`, `readout other hi` | the contrast when the held-out traces come from another event, aligned to the event start |
| `readout other event (peak-aligned)` | the same, aligned to the main peak |
| `readout label` | `no shared rise`, `stable template`, `event-specific`, or `not scorable` (fewer than ten pairs) |

`data/derived/fig3_a4_counts.npz`: `a`, `b` counts (6 x 89999) of the two electrode sets of DIV18 well A4 in 10-ms
bins; `electrodes_a`, `electrodes_b` channel identifiers; `seed`; `unit`; `bin_s`.
`paper/fig3_method.npz`: display traces of one event (`raw`, `countfit`, `sampled`, `a`, `b`, `bfit`, `pair`) and,
for the two assignments, `observed` late peaks, `count_hists` (200 draws of the expected count), `contrast`, `nulls`
(draws of the single-rise baseline of the contrast) and `pairs`.

## Matched challenge (Fig. 4, Fig. 5)

`round10/d_challenge_synthetic.csv`: one row per synthetic well, version and filter width.
`round10/d_challenge_real.csv`: the same for recorded backgrounds with a written tail.

| Column | Meaning |
|---|---|
| `set` | `synthetic` or `real` |
| `background` | spike-train statistic of the synthetic well (`poisson`, `regular`, `bursty`) or the source of the recorded background |
| `well` | index of the synthetic well, or well of the recording |
| `version` | `R` reference; `A` plateau (longer events, no second rise); `B` waves at a fixed latency; `C` waves with jittered latency; `N` more starts only; `untouched` the recording as it is |
| `depth` | depth of the modulation written into the tail (0 for `R`, `A`, `N`) |
| `waves`, `density` | number of waves per event; density of the written tail in spikes per 10-ms bin per electrode set (for recorded backgrounds it follows the recording's own level inside events) |
| `truth` | `yes` for `B` and `C`, `no` otherwise, `unknown` for untouched recordings |
| `starts written`, `starts per min`, `starts (ratio)` | events written; events found per minute; ratio to the reference version |
| `peaks per min (ratio)`, `peaks per min` | peak rate relative to the reference version of the same well, and the decision `yes` when the ratio exceeds 1.25 |
| `peaks per event ...`, `peaks per active s ...` | the same for two other simple read-outs |
| `one hump`, `thinned`, `native` | decision from the count against each reference: `yes` when both assignments are stated `more` |
| `O/E one hump` | mean over the assignments of late O / E |
| `other half` | held-out decision: `yes` when both assignments are labelled `stable template` or `event-specific`, `abstain` when either is not scorable |
| `label` | the common label of the two assignments, or `halves disagree` |
| `readout contrast`, `readout hump`, `readout other event`, `readout other event (peak-aligned)`, `readout pairs` | means over the two assignments of the quantities defined above |
| `excess over hump` | `readout contrast` minus `readout hump` |
| `one hump + other half`, `same minus other` | two combined rules examined in the supplement |

`paper/fig4b_reference_by_assignment.csv`: one row per background, version, filter width and assignment (`half`),
with `readout contrast`, `readout hump`, `readout hump hi`, `readout pairs`, `label`, `scorable` (at least ten pairs),
`threshold` = max(`readout hump hi`, `readout hump` + 0.10) and `margin` = `readout contrast` - `threshold`.
`paper/heldout_margins.csv`: one row per background, version and filter width: `margin` = the smaller margin of the
two assignments, `both_scorable`, `call` (`yes` when the margin is positive, `no`, or `abstain`), `density`.
`paper/fig4b_background_decisions.csv`: the 20-ms rows of the 47 backgrounds with source, the held-out call of the
untouched recording (`baseline_heldout`) and the three decisions.
`paper/fig4c_synthetic_pairs.csv`: the 360 synthetic versions at 20 ms with the decisions of the peak rate and of the
held-out read-out and whether each is `Correct`, `Wrong` or `Abstain` against `truth`.

## Published population-peak rule (Table II)

`paper/window_counts.csv`: one row per well of the DIV18 plate, kernel, assignment, padding and duration band.

| Column | Meaning |
|---|---|
| `well`, `condition` | well; `BIC` or `control` |
| `sd_ms` | standard deviation of the Gaussian kernel of the published rule (100 or 20 ms: two readings of "100 ms kernel") |
| `role` | which electrode set defined the event windows |
| `pad_ms` | padding added to both ends of a window before peaks are assigned to it |
| `band` | windows by duration: `all`, `lt1` (< 1 s), `1to2` (1 to < 2 s), `ge2` (2 s or more) |
| `windows`, `zero`, `one`, `multi` | number of windows; windows containing no, one, two or more peaks |
| `extra` | peaks after the first within a window, summed |
| `outside_total`, `peaks_total` | peaks outside all windows; all peaks of the well (the same in every band) |

For every well and assignment, `peaks_total` = `windows` - `zero` + `extra` + `outside_total` in the band `all`.
The windows of the two assignments describe the same activity and are not independent events.

## Organoid recordings on two clocks (Fig. S9)

`round10/x_trujillo_onelist_clocks.csv`: one row per recording day, well, stage, assignment, filter width and clock.
`clock` is `start` (times measured from the event onset) or `peak` (from the main peak); `events`, `events read`,
`reach the window`, `still active`, `readable pairs` count events at each step; `first peak on B` is the height of the
main peak on the held-out set; the `rise on B ...` columns are the late contrast (peak in 300-500 ms minus trough in
140-280 ms) on the held-out set for the events named, for another event and for the single-rise model (with band).
