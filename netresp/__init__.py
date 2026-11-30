"""netresp - reading population-rate peaks in multielectrode-array recordings of neuronal cultures.

Modules
  calibrate     command-line entry: ``python -m netresp.calibrate spikes.csv --duration 900 --out out_dir``
  peaknull      network events, the peak detector, the single-rise reference and the other references,
                the held-out read-out with its baselines, statements and abstention rules
  waves         binning, active electrodes, alternating halves, participation-defined bouts
  challenge     matched synthetic versions and tails written into recorded backgrounds
  laterise      targeted read-out of a second wave on two clocks (event onset, main peak)
  secondwave    order of electrodes and troughs between late peaks (descriptive)
  bench         synthetic wells with known structure and simple event rules
  data          the Recording container
  config        paths of raw data, working results and caches
  io.*          loaders for the public recording archives listed in data/SOURCES.md
"""
__version__ = "1.0.0"
