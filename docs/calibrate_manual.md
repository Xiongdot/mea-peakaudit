# `netresp.calibrate` — reading a peak count against what one rise and fall would give

All numbers quoted here come from discovery analyses on public recordings; the tables behind them are in
`results/frozen/`.

## The short recipe

A screen shows more (or fewer) peaks of the population firing rate after a treatment. Before that is read as "the
network starts more often" or "it rises again within an event", check three numbers, all computed from the recording:

1. **Starts.** How many network events per minute — and does that number survive another joining gap or the loss of
   any one electrode? This, not the peak count, answers "does the network start more often".
2. **Expected peaks.** Inside those events the detector reports *O* peaks. How many (*E*) would it report anyway if
   every event were one rise and one fall? Longer and denser events give more peaks without any second wave.
   *E* tells how much of a change in the count the changed shape of the events accounts for.
3. **Other electrodes.** Do the electrodes that did *not* choose the peaks rise at the peaks and fall at the troughs
   more than their own single rise and fall gives? This decides whether there is a common rise beyond one rise and
   fall. If so, does the same happen when they are taken from another event (a wave at a fixed latency) or not (a
   rise specific to this event)?

Naming a rhythm (say, "theta") takes spectral evidence in addition; a count above *E* does not say which structure.

## Running it

```
python -m netresp.calibrate spikes.csv --duration 900 --out out_dir
        [--per-half 8] [--sigmas-ms 10,20,40,80] [--draws 200] [--seed 1] [--min-events 10] [--no-self-check]
```

`--config configs/primary_20ms.yaml` (or `sensitivity_40ms.yaml`) sets these options from a parameter file; options
given on the command line take precedence. The constants of the method that are not options are listed in the
`fixed` block of `configs/primary_20ms.yaml`.

`spikes.csv`: columns `time_s` (seconds from the start of the recording) and `channel`; optional `recording` (several
recordings in one file), `condition` (a label that is carried through) and `duration_s` (instead of `--duration`).
Needs Python 3.12 and the packages of `requirements.txt` (`python -m pip install -e .`).
A recording of 20 minutes with 16 electrodes takes one to two minutes at 200 draws.

Output: `summary.txt` (the lines below per recording and filter width) and `calibration.csv` (one row per half of the
electrodes and filter width; every number behind the summary).

`--min-events`: recordings with fewer events on a half are not scored. The default is 10. The four-minute organoid
recordings in the paper were run with 4, and this is said wherever their numbers are given.

## What is computed

- **Network events.** On one half of the electrodes (every second one of the sorted active electrodes; the halves are
  then exchanged): an event starts when at least half of the electrodes have fired within the last 50 ms, ends when at
  most a fifth have; events less than 1 s apart are joined. No peak is looked for at this step.
- **Peak detector.** Pooled count in 10-ms bins, Gaussian smoothing of standard deviation σ (the "filter width"),
  local maxima with height ≥ 1.5 and prominence ≥ 1.0 spikes per bin, at least 80 ms apart. These thresholds were set
  for six to eight electrodes, which is why at most `--per-half` electrodes per half are used.
- **Late peaks.** Peaks 300 ms or more after the start of their event. Statements are about late peaks.
- **The identity.** peaks per minute = starts per minute × seconds of event per start × peaks per second of event.
  The three factors are printed; compare them between conditions, not only their product.
- **References for *E*** (the band is the central 95 % of the draws):

  | reference | what is kept | what it is for | what it cannot do |
  |---|---|---|---|
  | **one hump** (leads) | the length of every event and its best single rise and fall; independent noise of the electrodes' private dispersion | how many peaks one rise and fall per event gives | it is too high where firing is more regular than independent noise (two-fold in one culture) and 10–17 % low for clustered spikes; as a detector of true waves it is poor at 20 ms |
  | thinned | the same after deleting three quarters of the spikes at random, in the data and in the reference | the same question with a noise that is known; its band is that of the mean of 20 thinnings of one record | small structure (deletion costs sensitivity); often not scorable |
  | native | every electrode keeps a whole trace of its own, taken from another event of similar time, length and output | does the alignment of the electrodes within single events add peaks? | a peak at the same latency in every event; electrodes that each carry clear structure (the count is the same aligned or not); very unequal events (see self-check) |

  The three answer different questions. That a reference lies close to the count is not evidence that it is right.
- **Statement** (per half): *more* / *fewer* when *O* lies outside the band **and** differs from *E* by more than
  10 %; *not scorable* when both *O* and *E* are below 10 peaks; *as expected* otherwise. The ratio *O/E* is printed
  only when *E* ≥ 10. A recording is called *more* only when both halves say so; otherwise both statements are printed.
- **Self-check of the native reference.** One native surrogate is taken as the data and compared with surrogates of
  itself. Where that surrogate is itself stated *more* or *fewer* (the rule for data: outside the central 95 % of its
  surrogates and more than 10 % from their mean) the native statement is **withheld** ("abstained (self-check)");
  its numbers stay. The check fails in most sparse rat wells at baseline (ratio about 1.15–1.2 at 20 ms) and rarely
  elsewhere (`results/frozen/round10/k_calibration_r10_log.txt`).
  Matching the length of the events more tightly did not remove the bias (1.19 → 1.17 with the mismatch of lengths
  reduced six-fold); it comes with very unequal events (coefficient of variation of the event length 0.95 against
  0.25–0.3 in the mouse plates).
- **Read-out on the other half.** Late peaks and the troughs between consecutive peaks of the same event are located
  on one half; the other half is read at those instants (peak minus trough, divided by its mean level inside the
  events; numerator, divisor and number of pairs are printed; fewer than 10 pairs are not scored). Three references:
  - *one hump*: the read-out half keeps, in every event, only its own single rise and fall with independent noise;
  - *other event*: the read-out half taken from another, matched event, the two events aligned at their starts;
  - *aligned at the main peak*: the same with the two events aligned at their main peaks.

  Label: **no shared rise** (within the one-hump band, or less than 0.10 above its mean); **stable template** (above
  it, and the read-out from another event — on either clock — reaches at least half of the excess); **event-specific**
  (above it in the same event only); **not scorable**.

## Reading the output

```
recording 18|A3 [BIC]: 15.0 min, 12 electrodes used                      (a bicuculline well of the second Figshare plate)
  1 starts   5.27 events per min (gap 0.5 s: 5.33; 2 s: 5.20; one electrode left out: 5.27-5.27)
             on the halves: 5.13 starts per min x 2.40 s per start x 5.34 peaks per s of event = 65.8 peaks per min (20 ms; ...)
  2 peaks     40 ms, 77 events, late peaks | one hump: O 420, E 162.2 [148, 178], O-E +258, O/E 2.59 -> more
              | thinned: O 137, E 44.9 [42, 48], O-E +92, O/E 3.05 -> more
              | native: O 420, E 354.2 [339, 368], O-E +66, O/E 1.19 -> more | native self-check: O/E 1.04
  3 others    40 ms: read-out at late peaks minus troughs, same event +0.67; other event -0.01 [-0.05, +0.02],
              aligned at the main peak -0.00; one hump +0.02 [+0.01, +0.03]; 686 peak-trough pairs (369 / 317 per half);
              difference 2.89 over a level of 4.31 spikes per bin -> event-specific

recording B3 [Control]: 30.0 min, 16 electrodes used                     (a sparse rat well at baseline)
  1 starts   17.40 events per min (gap 0.5 s: 32.90; 2 s: 5.50; one electrode left out: 17.50-19.50)
             on the halves: 10.10 starts per min x 4.53 s per start x 0.68 peaks per s of event = 31.1 peaks per min (20 ms; ...)
  2 peaks     40 ms, 303 events, late peaks | one hump: O 395, E 207.1 [194, 219], O-E +188, O/E 1.91 -> more
              | thinned: O 0, E 0.7 [0, 1], O-E -0, E below 10: no ratio -> not scorable
              | native: O 395, E 240.3 [220, 259], O-E +155, O/E 1.64 -> abstained (self-check)
              | native self-check: O/E 1.34 (a surrogate is itself stated more than its surrogates: the native reference is biased on this recording and its statement is withheld)
  3 others    40 ms: read-out at late peaks minus troughs, same event +2.09; other event +0.01 [-0.10, +0.11],
              aligned at the main peak +0.64; one hump +0.70 [+0.60, +0.80]; 475 peak-trough pairs (390 / 85 per half);
              difference 1.26 over a level of 0.61 spikes per bin -> event-specific
```

(Actual output; lines wrapped here for reading.)

- **Line 1** is the number to compare between conditions when the question is "how often does the network start".
  In the first recording it does not depend on the joining gap. In the second it changes six-fold between a gap of
  0.5 s and 2 s: there is no stable start rate there, and whether two bouts half a second apart are one event that
  starts again or two events is a convention, not a measurement.
- **Line 2**: if the one-hump reference says *as expected*, the peaks are what events of this length and density
  give. Between two conditions compare the ratio of *O* with the ratio of *E*; they are two ratios — do not subtract
  them and call the remainder "false peaks".
- **Line 3** decides about a common rise. In the first recording the other electrodes follow the peaks (+0.67)
  far above their one-hump baseline (+0.02), and not when taken from another event on either clock: an event-specific
  rise. In the second the one-hump baseline is itself +0.70 — most of what looks like a read-out is the slow envelope
  that both halves share — and the excess above it is what counts.
- A read-out with few pairs over a small level can print a large number. In one organoid recording the earlier version
  printed a contrast of 16.8 from nine pairs over a level of 0.8 spikes per bin with a one-hump baseline of 10.4; it
  is now "not scorable". Look at the pairs, the difference and the level.

## How well this decides (matched challenge, known truth)

Synthetic wells with the same starts, event length and spike totals, in three versions — a smooth plateau, waves at a
fixed latency, waves at a latency that varies between events — and the same tails written into real recordings
(`analysis/150_r10_challenge.py`, `results/frozen/round10/d_challenge_log.txt`):

- peaks per minute and peaks per event call nearly every plateau a common rise; peaks per second of event, compared
  with short single-peak events, calls nothing;
- the read-out against its one-hump baseline called no synthetic plateau a common rise at 20 ms and recognised nearly
  all waves of depth 0.4 and most of depth 0.2; its labels were right in all but a few recognised synthetic wells;
- "same event minus other event" alone misses every wave at a fixed latency, and so does the native count;
- the count above the one-hump reference, used as a detector, misses about half of the waves at 20 ms and wrongly
  flags a third of the plateaus made of clustered spikes; at 40 ms it is better.

## Choosing the filter width

A Gaussian of standard deviation σ keeps exp(−2π²σ²f²) of a modulation at frequency f:

| σ | 2 Hz | 5 Hz | 10 Hz |
|---|---|---|---|
| 10 ms | 99 % | 95 % | 82 % |
| 20 ms | 97 % | 82 % | 45 % |
| 40 ms | 88 % | 45 % | 4 % |
| 80 ms | 60 % | 4 % | 0 % |

The detector's smallest distance between peaks (80 ms) limits it to 12.5 peaks per second whatever the filter.
Look at 20 and 40 ms; in sparse recordings (below about one spike per bin on a half) shallow waves are seen at 40 ms
and not at 20 ms. A reader who says yes when either width does must count the false statements of both.

## Where it must not be trusted

- **Few events or few peaks**: fewer than `--min-events` events, or fewer than 10 peaks observed and expected, or
  fewer than 10 peak–trough pairs — *not scorable*.
- **A single second wave per event** leaves no trough between two late peaks: the default read-out has no pairs. Use
  the targeted read-out `laterise.two_clocks` (valley 140–280 ms, late peak 300–500 ms after the main peak; the windows
  are those of one published preparation).
- **The clock.** "Stable template" means stable relative to the start of the event or to its main peak. Counted from
  the start, an event with a slow onset shows a "late rise" that is its only rise; the one-hump baseline exposes this
  (it gives the same number).
- **More than eight electrodes per half**: the thresholds of the detector are per pooled count.
- **The one-hump band** is a statement about the model's own draws.
- **The observation control** (`netresp.peaknull.thinning`): count the peaks again after deleting a share of the spikes
  at random, and after multiplying the smoothed count by the same share. Deleting half of the spikes at random raised
  the count in 13 of 14 control wells of one culture. The roughness of the raw counts (sum of squared differences of
  adjacent 10-ms counts over the sum of the counts) tells beforehand how sensitive a count is: the smoother the counts,
  the more deletion adds peaks.
- **A minimum peak distance of 1 s** (as in one published population-peak rule) protects the start count only while
  events are shorter than that.
- Everything was developed on two plates of mouse cortical cultures and on hPSC-derived and rat cultures of one
  laboratory; human organoids and hippocampal superbursts are the only material it was applied to afterwards.

## Functions

| function | purpose |
|---|---|
| `calibrate.calibrate_recording(rec)` | the table behind the summary for one `Recording` |
| `peaknull.calibrate_half(c_a, c_b, rng, ...)` | the same for explicit electrode × bin count matrices; `late_from`, `margin`, `ev`, `self_check`, `extra_rng` |
| `peaknull.outer_events`, `observed`, `hump_layout`, `expected_parametric`, `thinned_reference`, `thinned_band`, `Native` | the pieces |
| `peaknull.readout`, `readout_baseline`, `readout_label` | read-out on the other electrodes, its one-hump and peak-aligned references, the label |
| `peaknull.native_self_check` | a native surrogate taken as the data against surrogates of itself |
| `peaknull.rule_steps` | real traces against native surrogates when the detector's rules are switched on one by one |
| `peaknull.thinning` | the observation control |
| `laterise.late_rise`, `laterise.two_clocks` | the targeted read-out of a second wave, with latencies from the main peak and from the start |
| `secondwave.second_wave`, `trough_silence` | order of the electrodes at the main and the late peak; which electrodes carry the late wave |
| `challenge.challenge_well`, `write_tail`, `readings`, `decide` | the matched challenge |
| `comparators.logisi_pasq` | logISI burst detector (port of the R source published with Cotterill et al. 2016) |
