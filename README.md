# CSE 158 Assignment 2 — Twitch streamer discovery

`A2.ipynb` compares popularity, user-based kNN, and implicit ALS for recommending streamers a viewer has yet to interact with.

## Data and environment

Download the 109 MB Twitch subset of 100,000 viewers as `100k_a.csv` beside the notebook. [Download the benchmark CSV](https://mcauleylab.ucsd.edu/public_datasets/gdrive/twitch/100k_a.csv)

```bash
curl --fail --location --output 100k_a.csv \
  https://mcauleylab.ucsd.edu/public_datasets/gdrive/twitch/100k_a.csv
```

The benchmark was run on Python 3.14.0 on Apple silicon with the following package versions.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.4 pandas==2.3.3 scipy==1.18.1 \
  scikit-learn==1.9.1 matplotlib==3.11.2 implicit==0.7.3 \
  ipykernel==7.2.0 nbconvert==7.17.2
```

## Run and export

With the environment active, run the notebook and export `workbook.html` in one command.

```bash
python -m nbconvert --execute --to html --template classic \
  --ExecutePreprocessor.timeout=600 --output workbook A2.ipynb
```

Open `workbook.html` in a browser to see the executed results, tables, and figures.
