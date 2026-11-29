YOUR FULL NAME
YOUR EMAIL
Video: YOUR VIDEO LINK
Run: python check.py <pack_dir>

# Weather-station data checker

`check.py` reads a data pack and writes `flags.csv` (one row per problem I believe is real) into the folder you run it from.

## Setup and run

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # numpy + pandas only
.venv/bin/python check.py /path/to/pack        # the pack root, or its data/ folder
```

- **Required:** `data/<station>.csv`.
- **Optional:** `gps/<station>.nmea`, `stations.csv`, `maintenance_log.md`. If one is missing, the checks that need it are skipped and a note goes to stderr. The program does not crash.
- It takes about 3 s on the 8-station pack.
- The data pack is not in this repository (see `.gitignore`).

## Output

`flags.csv` has the columns `station_id, channel, start_utc, end_utc, issue, action, note`.
- `channel` is a data column, `all` (the whole logger) or `metadata`.
- `action` is one of:
  - **exclude:** wrong and cannot be repaired.
  - **correct:** wrong in a known way. The note says exactly how to fix it.
  - **keep:** looks wrong, but the evidence says it is real.
- Each note is one sentence with the numbers behind the decision. Where a maintenance-log entry about the same sensor is nearby, the note quotes it.
- Times are UTC. Some notes also give local time so they can be matched to the volunteers' notes.

## How a decision is made

1. **Time comes first.** A wrong clock makes every channel look broken, so timestamps are fixed before anything else runs.
2. **Every other check runs on the corrected data,** and each value it rejects is removed before the next check runs. One fault does not trigger five flags.
3. **Neighbouring stations are the main independent evidence.**
   - If neighbours saw the same thing, it is weather, so the action is **keep**.
   - If the error is a stable offset, a known unit factor or a clock shift, the action is **correct**.
   - Anything else is **exclude**.
   - When evidence is thin I chose exclude. A wrong correction silently damages the climate summary; a wrong exclusion only loses coverage.
4. **The maintenance log is evidence only.** It never creates a flag by itself. It is used to:
   - choose which side of a step is faulty,
   - test a logged date as the start of a drift,
   - quote context in notes.

## What each check does

| Area | Check | Action |
|---|---|---|
| Structure | Finds files by pattern, accepts common column-name variants, and reports a missing file or column | exclude |
| Timestamps | Unreadable timestamps; readings off the logging grid | exclude |
| Timestamps | Duplicates: identical copies are dropped, conflicting ones excluded | correct / exclude |
| Timestamps | A block of data appended a second time: dropped if identical to the original, excluded if different | correct / exclude |
| Timestamps | Gaps (never filled in) | exclude |
| Clock | The logger's offset from GPS time (from `$GPRMC` sentences with valid checksums) is compared with the offset implied by when sunlight peaks. Without a position, the comparison is with the other stations' sunlight. When both agree, the data is shifted and the note says whether the offset equals local time (DST-aware). When they disagree, or only one exists, the data is excluded. | correct / exclude |
| Position | The median GPS position is compared with `stations.csv`. GPS is used when its altitude matches the sheet elevation and it barely moves. | correct / exclude |
| Error codes | Isolated values such as −40/85 °C or −999 that stand far from the readings around them | exclude |
| Physical range | Temperature limits by elevation; pressure within ±60 hPa of the value expected for the station's elevation; humidity below 0; negative wind or rain | exclude |
| Stuck sensor | The same value repeated for hours while neighbours vary. Gaps of up to 1 h are bridged. Calm wind, dry rain and night sunlight are allowed to stay constant. | exclude |
| Humidity | Pinned at or above 99.5% for hours in dry, sunny conditions | exclude |
| Humidity | A few readings slightly above 100% during rain or fog are clipped to 100%; long saturation in real rain or fog | correct / keep |
| Spikes | Short jumps that return to normal. Kept if most neighbours saw the same jump within 3 h, or if strong wind, warming and drying arrive together (a downslope windstorm). | exclude / keep |
| Sunlight | Light while the sun is more than 5° below the horizon, zero in full daylight, readings above 1.3× the clear-sky limit (the limit is scaled for elevation), and a sensor covered compared with neighbours | exclude |
| Dew point | Dew point above air temperature | exclude |
| Steps | Pressure and daytime temperature are compared with neighbours, with each neighbour's fixed level difference removed. A stable step is corrected by subtracting it from the faulty side; an unstable one is excluded. | correct / exclude |
| Daytime overheating | Sunlit readings drift away from neighbours while nights still agree. A "flat, then rising" line is fitted, and a logged visit to the shield is tried as the start date. | exclude |
| Site difference | A station that differs from its neighbours steadily, with no step, for example a colder mountain site | keep |
| Wind units | The station-to-neighbour speed ratio steps by a known factor (×3.6 for m/s, ×1.852 for knots, ×1.609 for mph). Either side of the change can be the faulty one. Neighbours' own unit errors are undone first. | correct / exclude |
| Wind direction | A steady rotation compared with neighbours | correct / exclude |
| Rain | A blocked gauge: almost nothing on rainy days when nearby stations got a lot, often followed by a sudden release when it is cleared | exclude |
| Rain | Impossible bursts in dry, sunny air | exclude |
| Output | Nearby rows are merged into episodes. When 3 or more channels fail together, they are written as one `all` row. | — |

## Assumptions

- Timestamps are UTC, and readings are 10-minute averages. The grid uses the network's most common logging interval.
- Sun times use the NOAA approximation. Local time uses America/Denver for longitudes between −115° and −100°, and longitude/15 h elsewhere. Local time only affects the wording of notes.
- A step is assumed to be on the side after a logged visit to that sensor. If there is no such visit, it is assumed to be on the shorter segment.
- A gap gets an `all, exclude` row so that the lost coverage is visible, even though there are no rows to remove.
- For S04's overheating, the note says to exclude daytime readings only. The row covers the whole period, because flags.csv cannot separate day from night.

## Testing

`tests/inject_faults.py <pack> <workdir>` makes a disguised copy of a pack. It renames every station, shifts all dates (data and GPS) by 30 days, and injects five faults:
- a stuck temperature,
- a +5 hPa pressure step,
- wind logged in m/s,
- a −2 h clock jump,
- a network-wide cold snap.

It then checks that each fault is found with the right action, and that the cold snap is **not** excluded. All checks pass. I also ran the checker on copies with:
- no GPS, no `stations.csv` or no log,
- renamed or missing columns,
- 1, 5 or 12 stations,
- holes inside a stuck run,
- a wrong unit at the start of the record,
- an empty result.

## What I did not get to

- Less common unit fixes: Fahrenheit/Kelvin, humidity given as 0–1, rain as a running counter or in inches, sea-level instead of station pressure.
- Slow clock drift, and correcting a clock from the sun alone. Without GPS, a clock error is excluded rather than corrected.
- Keep rules for night inversions and cold air pooling on the plains, snowmelt in unheated gauges, local showers, and shading.
- Per-station logging intervals. A station on a different interval is reported, and only its rows on the network grid are checked.
- Thresholds are set in `CFG` at the top of `check.py` and tuned on one six-week pack. They will need checking on others.
- `checks_spec.json` is my full design list (125 issue types). The checker implements the subset described above.
