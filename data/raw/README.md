# data/raw

Downloaded public recordings go here, one folder per data set, with the folder names of `data/SOURCES.md`:

```
data/raw/figshare_27110542/day17_potassium4.2_spikes.csv
data/raw/figshare_27110542/day18_potassium4.2_spikes2.csv
data/raw/tampere_gin/repo/            (git clone)
data/raw/tampere_gin/files/           (written by analysis/00_fetch_tampere.py)
data/raw/zenodo_4751759_trujillo2019/ (written by analysis/134_r9_fetch_external.py)
data/raw/gladkov2018_osf_eaf7k/       (written by analysis/134_r9_fetch_external.py)
data/raw/dandi_001603/                (written by analysis/121_r8_fetch_public.py)
data/raw/ciba2020_synchrony/MEA-TS-Data.zip
```

Nothing in this folder except this file is part of the repository (`.gitignore`). To keep the recordings elsewhere,
set the environment variable `MEA_PEAKAUDIT_DATA` to the folder that holds these sub-folders.
