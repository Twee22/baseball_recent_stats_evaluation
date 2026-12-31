"""Download the Statcast columns this project needs, and load them as one row per PA.

The data lives in two files: days 1-28 of each month, and days 29-31. The split exists
because the original download stopped at the 28th; keeping it means that (large) file
never has to be downloaded again.
"""
import calendar
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

START_YEAR, END_YEAR = 2013, 2023
MAIN_FILE = "statcast_data.csv"             # days 1-28
MONTH_END_FILE = "statcast_month_ends.csv"  # days 29-31

COLUMNS = ["game_date", "game_type", "game_pk", "at_bat_number", "pitch_number",
           "batter", "pitcher", "events"]


def _fetch_range(start, end, retries=3):
    from pybaseball import statcast
    for attempt in range(1, retries + 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = statcast(start_dt=start, end_dt=end, verbose=False)
            n = 0 if df is None else len(df)
            print(f"  {start} to {end}: {n} pitches", flush=True)
            return df[COLUMNS] if n else None
        except Exception as e:
            print(f"  {start} to {end}: attempt {attempt} failed: {e}", flush=True)
    raise RuntimeError(f"Could not download {start} to {end}")


def _download(ranges, output_file, workers=4):
    """Download every range, or fail: a partial file is never left at output_file."""
    partial = output_file + ".partial"
    with ThreadPoolExecutor(workers) as ex:
        header = True
        for df in ex.map(lambda r: _fetch_range(*r), ranges):
            if df is not None:
                df.to_csv(partial, mode="w" if header else "a", header=header, index=False)
                header = False
    if header:
        raise RuntimeError("No data was downloaded")
    os.replace(partial, output_file)


def ensure_data():
    months = [(y, m) for y in range(START_YEAR, END_YEAR + 1) for m in range(3, 11)]
    if not os.path.exists(MAIN_FILE):
        print(f"Downloading {MAIN_FILE} (slow)...")
        _download([(f"{y}-{m:02d}-01", f"{y}-{m:02d}-28") for y, m in months], MAIN_FILE)
    if not os.path.exists(MONTH_END_FILE):
        print(f"Downloading {MONTH_END_FILE}...")
        _download([(f"{y}-{m:02d}-29", f"{y}-{m:02d}-{calendar.monthrange(y, m)[1]}")
                   for y, m in months if m != 10], MONTH_END_FILE)  # late Oct is all postseason


def _read_pa_rows(path):
    """Stream a pitch-level CSV, keeping only rows that end a PA (those with an event)."""
    reader = pacsv.open_csv(
        path,
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(
            include_columns=COLUMNS, column_types={c: pa.string() for c in COLUMNS}))
    batches = [b.filter(pc.not_equal(b.column("events"), "")) for b in reader]
    return pa.Table.from_batches(batches).to_pandas()


def load_plate_appearances():
    """All regular-season events, one row each, in chronological order per batter."""
    ensure_data()
    df = pd.concat([_read_pa_rows(MAIN_FILE), _read_pa_rows(MONTH_END_FILE)])
    df = df[df["game_type"] == "R"].copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    for c in ["game_pk", "at_bat_number", "pitch_number", "batter", "pitcher"]:
        df[c] = df[c].astype(float).astype("int64")
    df = df.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
    return df.sort_values(["batter", "game_date", "game_pk", "at_bat_number", "pitch_number"],
                          ignore_index=True)


if __name__ == "__main__":
    ensure_data()
