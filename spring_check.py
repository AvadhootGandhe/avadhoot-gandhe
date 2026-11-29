#!/usr/bin/env python3
"""Create a March-May data pack, run check.py, and report usable row ranges."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

import check


RANGE_COLUMNS = [
    "station_id",
    "source_file",
    "source_row_start",
    "source_row_end",
    "spring_row_start",
    "spring_row_end",
    "start_utc",
    "end_utc",
    "row_count",
]


def resolve_source(path):
    source = path.expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"input folder not found: {source}")
    if (source / "data").is_dir():
        return source, source / "data"
    if list(source.glob("*.csv")) and source.name.lower() == "data":
        return source.parent, source
    if list(source.glob("*.csv")):
        return source, source
    raise ValueError(f"no data folder or CSV files found in {source}")


def timestamp_column(columns):
    aliases = set(check.ALIASES["timestamp_utc"])
    matches = [
        column
        for column in columns
        if column.strip().lower() == "timestamp_utc"
        or column.strip().lower() in aliases
    ]
    if len(matches) != 1:
        raise ValueError(
            "each station CSV must have exactly one recognized timestamp column "
            "(timestamp_utc, timestamp, time, datetime, or time_utc)"
        )
    return matches[0]


def copy_optional_inputs(source_root, output_root, station_ids):
    stations_file = source_root / "stations.csv"
    maintenance_files = [
        path for path in source_root.glob("maintenance_log*") if path.is_file()
    ]
    gps_source = source_root / "gps"
    gps_files = [
        gps_source / f"{station_id}.nmea"
        for station_id in station_ids
        if (gps_source / f"{station_id}.nmea").is_file()
    ]

    stale = []
    if (output_root / "stations.csv").exists() and not stations_file.is_file():
        stale.append(output_root / "stations.csv")
    expected_logs = {path.name for path in maintenance_files}
    stale.extend(
        path
        for path in output_root.glob("maintenance_log*")
        if path.is_file() and path.name not in expected_logs
    )
    expected_gps = {path.name for path in gps_files}
    stale.extend(
        path
        for path in (output_root / "gps").glob("*.nmea")
        if path.is_file() and path.name not in expected_gps
    )
    if stale:
        names = ", ".join(sorted(str(path.relative_to(output_root)) for path in stale))
        raise ValueError(
            f"output folder contains optional inputs not present in the source ({names}); "
            "choose a clean output folder"
        )

    if stations_file.is_file():
        shutil.copy2(stations_file, output_root / stations_file.name)

    for path in maintenance_files:
        shutil.copy2(path, output_root / path.name)

    if gps_files:
        gps_target = output_root / "gps"
        gps_target.mkdir(parents=True, exist_ok=True)
        for gps_file in gps_files:
            shutil.copy2(gps_file, gps_target / gps_file.name)


def write_spring_data(datadir, output_data):
    output_data.mkdir(parents=True, exist_ok=True)
    row_info = {}
    total_spring_rows = 0

    files = sorted(
        path for path in datadir.glob("*.csv") if path.name.lower() != "stations.csv"
    )
    if not files:
        raise ValueError(f"no station CSV files found in {datadir}")
    source_stems = {path.stem for path in files}
    stale_files = [
        path
        for path in output_data.glob("*.csv")
        if path.stem not in source_stems
    ]
    if stale_files:
        names = ", ".join(sorted(path.name for path in stale_files))
        raise ValueError(
            f"output data folder contains CSVs not present in the input ({names}); "
            "choose a clean output folder"
        )

    for path in files:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        ts_column = timestamp_column(frame.columns)
        timestamps = check.parse_ts(frame[ts_column])
        spring_mask = timestamps.notna() & timestamps.dt.month.isin([3, 4, 5])
        spring = frame.loc[spring_mask].copy()
        spring_timestamps = timestamps.loc[spring_mask].reset_index(drop=True)
        spring["__source_row"] = spring.index + 1
        spring["__spring_row"] = range(1, len(spring) + 1)
        output_path = output_data / path.name
        spring.drop(columns=["__source_row", "__spring_row"]).to_csv(
            output_path, index=False
        )
        invalid_timestamp_count = int(timestamps.isna().sum())
        if invalid_timestamp_count:
            print(
                f"note: {path.name}: skipped {invalid_timestamp_count} rows with "
                "unreadable timestamps because their season cannot be determined",
                file=sys.stderr,
            )
        if spring.empty:
            continue

        station_id = path.stem
        row_info[station_id] = pd.DataFrame(
            {
                "timestamp": spring_timestamps,
                "source_row": spring["__source_row"].to_numpy(),
                "spring_row": spring["__spring_row"].to_numpy(),
            }
        )
        total_spring_rows += len(spring)

    if total_spring_rows == 0:
        raise ValueError("no rows dated March through May were found")
    return row_info


def make_ranges(output_root, row_info):
    flags_path = output_root / "flags.csv"
    if not flags_path.is_file():
        raise FileNotFoundError(f"checker did not create {flags_path}")
    flags = pd.read_csv(flags_path, dtype=str, keep_default_na=False)
    required = {"station_id", "channel", "start_utc", "end_utc", "action"}
    missing = required - set(flags.columns)
    if missing:
        raise ValueError(f"checker flags.csv is missing columns: {', '.join(sorted(missing))}")

    range_rows = []
    for station_id, rows in row_info.items():
        timestamps = rows["timestamp"]
        invalid = pd.Series(False, index=rows.index)
        station_flags = flags[flags["station_id"] == station_id]

        for flag in station_flags.itertuples(index=False):
            if flag.action == "keep" or flag.channel == "metadata":
                continue
            if flag.action not in {"correct", "exclude"}:
                raise ValueError(
                    f"unrecognized flag action {flag.action!r} for {station_id}"
                )
            start = pd.to_datetime(flag.start_utc, errors="coerce")
            end = pd.to_datetime(flag.end_utc, errors="coerce")
            if pd.isna(start) or pd.isna(end):
                raise ValueError(
                    f"unreadable flag interval for station {station_id}: "
                    f"{flag.start_utc!r} to {flag.end_utc!r}"
                )
            invalid |= timestamps.between(start, end)

        valid_positions = (~invalid).to_numpy().nonzero()[0]
        if not len(valid_positions):
            continue

        run_start = previous = valid_positions[0]
        runs = []
        for position in valid_positions[1:]:
            source_row_gap = (
                rows.iloc[position]["source_row"]
                != rows.iloc[previous]["source_row"] + 1
            )
            if position != previous + 1 or source_row_gap:
                runs.append((run_start, previous))
                run_start = position
            previous = position
        runs.append((run_start, previous))

        for first, last in runs:
            first_row = rows.iloc[first]
            last_row = rows.iloc[last]
            range_rows.append(
                {
                    "station_id": station_id,
                    "source_file": f"data/{station_id}.csv",
                    "source_row_start": int(first_row["source_row"]),
                    "source_row_end": int(last_row["source_row"]),
                    "spring_row_start": int(first_row["spring_row"]),
                    "spring_row_end": int(last_row["spring_row"]),
                    "start_utc": first_row["timestamp"].strftime("%Y-%m-%d %H:%M"),
                    "end_utc": last_row["timestamp"].strftime("%Y-%m-%d %H:%M"),
                    "row_count": last - first + 1,
                }
            )

    ranges = pd.DataFrame(range_rows, columns=RANGE_COLUMNS)
    ranges.to_csv(output_root / "valid_ranges.csv", index=False)
    return ranges


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Copy March-May station data, run check.py on the copy, and write "
            "ranges of rows with no exclude/correct flags."
        )
    )
    parser.add_argument(
        "pack",
        nargs="?",
        type=Path,
        default=Path("."),
        help="data pack root or its data/ folder (default: current folder)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output pack folder (default: <pack root>/spring_output)",
    )
    args = parser.parse_args()

    try:
        source_root, datadir = resolve_source(args.pack)
        output_root = (
            args.output.expanduser().resolve()
            if args.output
            else source_root / "spring_output"
        )
        if (
            output_root == source_root
            or output_root == datadir
            or output_root.is_relative_to(datadir)
        ):
            raise ValueError("output folder must be different from the input folder")

        row_info = write_spring_data(datadir, output_root / "data")
        copy_optional_inputs(source_root, output_root, list(row_info))
        checker_path = Path(__file__).with_name("check.py")
        subprocess.run(
            [sys.executable, str(checker_path), str(output_root)],
            cwd=output_root,
            check=True,
        )
        ranges = make_ranges(output_root, row_info)
        print(f"wrote spring data to {output_root / 'data'}")
        print(f"wrote usable row ranges to {output_root / 'valid_ranges.csv'}")
        print(f"{len(ranges)} usable range(s); keep flags are included")
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
