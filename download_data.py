"""Download the Beijing PM2.5 dataset into data/.

1) Official source (UCI, DOI 10.24432/C5JS49) is tried first.
2) If UCI cannot be reached, a public GitHub copy of the same CSV is used.
Either way the file is checked against the paper's Table 2 (43,824 rows, 41,757 PM2.5 values).
"""
import io
import os
import urllib.request
import zipfile

import pandas as pd

OUT = "data/PRSA_data_2010.1.1-2014.12.31.csv"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip"
MIRROR = ("https://raw.githubusercontent.com/TrainingByPackt/Applied-Supervised-Learning-with-R/"
          "master/Lesson03/PRSA_data_2010.1.1-2014.12.31.csv")


def from_uci():
    raw = urllib.request.urlopen(UCI_ZIP, timeout=30).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        return z.read(name)


def from_mirror():
    return urllib.request.urlopen(MIRROR, timeout=30).read()


os.makedirs("data", exist_ok=True)
try:
    content = from_uci()
    print("Downloaded from UCI.")
except Exception as error:
    print("UCI download failed (", error, ") - using the GitHub copy instead.")
    content = from_mirror()

with open(OUT, "wb") as f:
    f.write(content)

df = pd.read_csv(OUT, na_values="NA")
print("Rows:", len(df), "| PM2.5 values:", df["pm2.5"].count(), "| missing:", df["pm2.5"].isna().sum())
assert len(df) == 43824 and df["pm2.5"].count() == 41757, "Dataset does not match Table 2 of the paper!"
print("OK - matches Table 2 of the paper.")
