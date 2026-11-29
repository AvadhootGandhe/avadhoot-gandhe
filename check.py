#!/usr/bin/env python3
"""Weather-station data checker.

Usage:  python check.py <pack_dir>
Writes flags.csv (station_id, channel, start_utc, end_utc, issue, action, note)
into the current working directory.

<pack_dir> is the data pack root (containing data/, gps/, stations.csv,
maintenance_log.md) or its data/ folder. Only data/*.csv is required; every
other input is optional and the checks that need it are skipped if absent.

Design reference: checks_spec.json (issue IDs in comments, e.g. TS_C04).
"""
import math
import re
import sys
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

# --------------------------------------------------------------------------
# CONFIG: every threshold lives here (values match checks_spec.json)
# --------------------------------------------------------------------------
CHANNELS = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "wind_dir_deg", "rain_mm", "ghi_wm2"]
ALIASES = {
    "timestamp_utc": ["timestamp", "time", "datetime", "time_utc"],
    "temp_c": ["temp", "temperature", "air_temp_c"],
    "rh_pct": ["rh", "humidity", "relative_humidity"],
    "pressure_hpa": ["pressure", "baro_hpa", "p_hpa"],
    "wind_kmh": ["wind_speed_kmh", "wind", "ws_kmh"],
    "wind_dir_deg": ["wind_dir", "wd_deg", "wind_direction"],
    "rain_mm": ["rain", "precip_mm"],
    "ghi_wm2": ["ghi", "solar_wm2", "irradiance"],
}
UNITS = {"temp_c": "C", "rh_pct": "%", "pressure_hpa": "hPa", "wind_kmh": "km/h",
         "wind_dir_deg": "deg", "rain_mm": "mm", "ghi_wm2": "W/m2"}
NICE = {"temp_c": "Temperature", "rh_pct": "Humidity", "pressure_hpa": "Pressure", "wind_kmh": "Wind speed",
        "wind_dir_deg": "Wind direction", "rain_mm": "Rain", "ghi_wm2": "Sunlight"}
CFG = {
    "episode_max_gap_rows": 6,
    "min_gap_rows": 3,
    "collapse_min_channels": 3,
    "global_sentinels": [-9999, -999, -99.9, -99, 999, 999.9, 9999, 65535, 32767, -32768, 255],
    "sentinels": {"temp_c": [-40.0, 85.0, 127.9, -127.0], "rh_pct": [0.0, 255.0]},
    "sentinel_min_jump": {"temp_c": 10, "rh_pct": 30, "pressure_hpa": 20, "wind_kmh": 50,
                          "wind_dir_deg": 1e9, "rain_mm": 20, "ghi_wm2": 500},
    "sentinel_max_run": 6,
    "range": {"rh_pct": (0, 103), "wind_kmh": (0, 200), "wind_dir_deg": (0, 360),
              "rain_mm": (0, 30), "ghi_wm2": (-10, 1400)},
    "temp_range_by_elev": [(2000, -40, 38), (99999, -45, 30)],
    "pressure_tol_hpa": 60,
    "stuck": {  # min_rows, exempt values, min std of peer reference over the run
        "temp_c": (18, [], 0.5), "rh_pct": (18, [], 3.0), "pressure_hpa": (36, [], 0.3),
        "wind_kmh": (12, [0.0], 2.0), "wind_dir_deg": (12, [], 10.0),
        "rain_mm": (36, [0.0], 0.0), "ghi_wm2": (6, [0.0], 20.0)},
    "spike": {  # window, n_sigma, min_scale, max_step (rate of change)
        "temp_c": (13, 6, 0.3, 5.0), "rh_pct": (13, 6, 2.0, 30.0),
        "pressure_hpa": (13, 6, 0.3, 2.0), "wind_kmh": (13, 8, 3.0, 60.0)},
    "spike_max_rows": 3,
    "peer_lag_min": 180,
    "corroboration_fraction": 0.5,
    "nearest": {"k": 3, "max_km": 60, "max_elev_m": 400},
    "nearest_channels": ["wind_kmh", "wind_dir_deg", "rain_mm"],
    "step": {"temp_c": (4, 1.0), "pressure_hpa": (4, 1.0), "wind_dir_deg": (4, 20.0)},
    "step_min_days": 2,
    "ratio_step_min": math.log(1.5),
    "unit_factors": {"m/s": 3.6, "knots": 1.852, "mph": 1.609344},
    "factor_tol": 0.15,
    "site_temp_keep_c": 3.0,
    "site_wind_ratio_band": (0.67, 1.5),
    "rh_pinned": {"bound": 99.5, "window": 144, "min_fraction": 0.8},
    "rh_overshoot_max_run": 6,
    "rain_intensity_mult": 5.0, "rain_intensity_floor": 2.0,
    "rain_undercatch": {"min_days": 7, "min_ref_mm": 15, "min_wet_days": 2, "low": 0.5, "ok": 0.8},
    "ghi_cover_ratio": 0.6,
    "gps": {"max_offset_min": 5, "solar_agree_min": 30, "solar_only_min": 60,
            "min_corr": 0.6, "pos_max_m": 1000, "alt_tol_m": 50, "jitter_max_m": 50},
    "chinook": {"wind": 40, "dtemp": 5, "drh": 20, "hours": 3},
    "local_tz": "America/Denver",
}

FLAGS = []
WARN = []
PENDING = []
NET_GHI = None


def warn(msg):
    WARN.append(msg)
    print("note:", msg, file=sys.stderr)


def fmt(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M")


def add_flag(sid, ch, start, end, issue, action, note, conf="high"):
    assert action in ("exclude", "correct", "keep")
    if conf == "low":
        note = note.rstrip(".") + " (low confidence)."
    FLAGS.append(dict(station_id=sid, channel=ch, start=pd.Timestamp(start), end=pd.Timestamp(end),
                      issue=issue, action=action, note=note))


def runs(mask, max_gap=0):
    """Return (i0, i1) inclusive index runs of True, merging runs separated by <= max_gap False."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    idx = np.flatnonzero(m)
    out = []
    s = p = idx[0]
    for i in idx[1:]:
        if i - p - 1 <= max_gap:
            p = i
        else:
            out.append((s, p)); s = p = i
    out.append((s, p))
    return out


def mad(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


# --------------------------------------------------------------------------
# 1. LOAD
# --------------------------------------------------------------------------
def resolve_pack(arg):
    p = Path(arg).expanduser().resolve()
    if not p.exists():
        sys.exit(f"pack folder not found: {p}")
    if (p / "data").is_dir():
        return p, p / "data"
    if list(p.glob("*.csv")) and not (p / "stations.csv").exists():
        return p.parent, p  # given the data/ folder itself
    return p, p


def read_stations(root):
    f = root / "stations.csv"
    if not f.exists():
        warn("stations.csv not found: elevation/position checks use GPS only or are skipped")
        return {}
    st = pd.read_csv(f, dtype=str)
    st.columns = [c.strip().lower() for c in st.columns]
    if "station_id" not in st.columns:
        warn("stations.csv has no station_id column; ignoring it")
        return {}
    out = {}
    for _, r in st.iterrows():
        def num(k):
            try:
                return float(r.get(k))
            except (TypeError, ValueError):
                return np.nan
        out[str(r["station_id"]).strip()] = dict(
            name=r.get("name", ""), lat=num("lat"), lon=num("lon"), elev=num("elevation_m"),
            installed=pd.to_datetime(r.get("installed"), errors="coerce"),
            interval=num("logger_interval_min"))
    return out


def parse_ts(s):
    s = s.astype(str).str.strip()
    t = pd.to_datetime(s, format="%Y-%m-%d %H:%M", errors="coerce")
    bad = t.isna()
    if bad.any():
        alt = pd.to_datetime(s[bad], errors="coerce", utc=True, format="mixed")
        t.loc[bad] = alt.dt.tz_convert(None)
        still = t.isna() & s.str.fullmatch(r"\d{9,11}")
        if still.any():
            t.loc[still] = pd.to_datetime(s[still].astype(int), unit="s")
    return t


NA_TOKENS = {"", "na", "nan", "null", "none", "--", "-"}


def read_station_csv(sid, path):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    rename = {}
    for c in raw.columns:
        k = c.strip().lower()
        for std, al in ALIASES.items():
            if k == std or k in al:
                rename[c] = std
    raw = raw.rename(columns=rename)
    if "timestamp_utc" not in raw.columns:
        PENDING.append((sid, "missing timestamp column", "Station file has no timestamp column so none of its data can be placed in time."))
        return None
    df = pd.DataFrame({"ts": parse_ts(raw["timestamp_utc"])})
    for ch in CHANNELS:
        if ch not in raw.columns:
            df[ch] = np.nan; df[ch + "__bad"] = False
            df[ch + "__missingcol"] = True
            continue
        s = raw[ch].astype(str).str.strip().str.replace(",", ".", regex=False)
        s = s.str.replace(r"[^\d.\-eE+]+$", "", regex=True)
        isna = s.str.lower().isin(NA_TOKENS)
        v = pd.to_numeric(s.where(~isna), errors="coerce")
        df[ch] = v.astype(float)
        df[ch + "__bad"] = v.isna() & ~isna
    n_bad_ts = int(df["ts"].isna().sum())
    if n_bad_ts:
        good = df["ts"].dropna()
        add_flag(sid, "all", good.min(), good.max(), "unparseable timestamps", "exclude",
                 f"{n_bad_ts} rows have a timestamp that cannot be read, so they were dropped.")
    return df[df["ts"].notna()].reset_index(drop=True)


def read_log(root):
    files = sorted(root.glob("maintenance_log*"))
    if not files:
        warn("no maintenance log found: notes will have no log references")
        return []
    out = []
    for line in files[0].read_text(errors="replace").splitlines():
        m = re.match(r"\s*(\d{4}-\d{2}-\d{2})\s+(\S+)\s+(.*)", line)
        if m:
            first = re.split(r"(?<=[a-z\)])[.?!]\s", m.group(3).strip())[0].strip().rstrip(".?!")
            out.append(dict(date=pd.Timestamp(m.group(1)), sid=m.group(2), text=first.replace('"', "'")))
    return out


LOG = []


LOG_WORDS = {
    "all": ["battery", "clock", "reboot", "power", "data", "website", "sim", "same day", "stopped", "logger"],
    "temp_c": ["shield", "paint", "temperature", "temp", "radiation", "sun"],
    "rh_pct": ["humidity", "shield", "wet"],
    "pressure_hpa": ["pressure", "barometer", "board"],
    "wind_kmh": ["anemometer", "wind", "cups"], "wind_dir_deg": ["vane", "wind", "anemometer"],
    "rain_mm": ["rain", "gauge", "funnel"], "ghi_wm2": ["solar", "panel", "snow", "sun", "pyranometer"],
    "metadata": ["moved", "gps", "position", "install"],
}


def log_ref(sid, start, window_days=2, ch="all"):
    """Nearest maintenance-log entry for this station that mentions this channel."""
    best = None
    words = LOG_WORDS.get(ch, [])
    for e in LOG:
        if e["sid"] != sid or not any(w in e["text"].lower() for w in words):
            continue
        d = abs((e["date"] - pd.Timestamp(start).normalize()).days)
        if d <= window_days and (best is None or d < best[0]):
            best = (d, e)
    if not best:
        return ""
    e = best[1]
    txt = e["text"] if len(e["text"]) <= 80 else e["text"][:77].rstrip() + "..."
    return f" (log {e['date']:%d %b}: {txt})"


def log_near(sid, ts, days=1, ch=None):
    words = LOG_WORDS.get(ch) if ch else None
    return any(e["sid"] == sid and abs((e["date"] - pd.Timestamp(ts).normalize()).days) <= days
               and (words is None or any(w in e["text"].lower() for w in words)) for e in LOG)


# --------------------------------------------------------------------------
# GPS (NMEA)
# --------------------------------------------------------------------------
def nmea_ok(sentence):
    m = re.match(r"\$([^*]*)\*([0-9A-Fa-f]{2})\s*$", sentence)
    if not m:
        return False
    c = 0
    for ch in m.group(1):
        c ^= ord(ch)
    return c == int(m.group(2), 16)


def dm_to_deg(v, hemi):
    try:
        v = float(v)
    except ValueError:
        return np.nan
    d = int(v // 100); deg = d + (v - 100 * d) / 60
    return -deg if hemi in ("S", "W") else deg


def read_gps(path):
    rmc, gga, n_bad = [], [], 0
    for order, line in enumerate(path.read_text(errors="replace").splitlines()):
        if "," not in line or "$" not in line:
            continue
        lt, sent = line.split(",", 1)
        lts = pd.to_datetime(lt.strip(), errors="coerce")
        if pd.isna(lts):
            continue
        sent = sent.strip()
        if not nmea_ok(sent):
            n_bad += 1; continue
        f = sent.split("*")[0].split(",")
        try:
            if f[0].endswith("RMC") and len(f) >= 10 and f[2] == "A":
                t, d = f[1], f[9]
                utc = pd.Timestamp(year=2000 + int(d[4:6]), month=int(d[2:4]), day=int(d[0:2]),
                                   hour=int(t[0:2]), minute=int(t[2:4]), second=int(float(t[4:])))
                rmc.append(dict(order=order, logger=lts, utc=utc, lat=dm_to_deg(f[3], f[4]), lon=dm_to_deg(f[5], f[6])))
            elif f[0].endswith("GGA") and len(f) >= 10 and f[6] not in ("", "0"):
                sats = int(f[7] or 0); hdop = float(f[8] or 99)
                if sats >= 4 and hdop <= 5:
                    gga.append(dict(order=order, logger=lts, lat=dm_to_deg(f[2], f[3]),
                                    lon=dm_to_deg(f[4], f[5]), alt=float(f[9])))
        except (ValueError, IndexError):
            continue
    rmc = pd.DataFrame(rmc); gga = pd.DataFrame(gga)
    if len(rmc):
        rmc["offset_min"] = (rmc["logger"] - rmc["utc"]).dt.total_seconds() / 60
    return rmc, gga, n_bad


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------
# SUN
# --------------------------------------------------------------------------
def sun_cosz(times, lat, lon):
    """Cosine of solar zenith angle (NOAA approximation); times are UTC."""
    t = pd.DatetimeIndex(times)
    hour = t.hour.values + t.minute.values / 60 + t.second.values / 3600
    g = 2 * np.pi / 365 * (t.dayofyear.values - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)


def sun_elev(times, lat, lon):
    return 90 - np.degrees(np.arccos(np.clip(sun_cosz(times, lat, lon), -1, 1)))


def clear_sky(times, lat, lon, elev_m):
    cz = sun_cosz(times, lat, lon)
    cs = np.where(cz > 0.01, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 0.01)), 0.0)
    return cs * (1 + 0.08 * (0 if np.isnan(elev_m) else elev_m) / 1000)


def best_lag(times, ghi, ref_fn, max_h=14):
    """Lag L (minutes) maximising corr(ghi(t), ref(t - L)); measured clock = true + L."""
    ok = ~np.isnan(ghi)
    if ok.sum() < 144:
        return np.nan, np.nan
    t = pd.DatetimeIndex(times)[ok]; y = ghi[ok]
    best = (np.nan, -2)
    for L in range(-max_h * 60, max_h * 60 + 1, 10):
        r = ref_fn(t - pd.Timedelta(minutes=L))
        if np.nanstd(r) == 0:
            continue
        m = ~np.isnan(r)
        c = np.corrcoef(y[m], r[m])[0, 1]
        if c > best[1]:
            best = (L, c)
    return best


def local_offset_min(ts, lon):
    if ZoneInfo is not None and -115 <= lon <= -100:
        off = pd.Timestamp(ts).tz_localize("UTC").tz_convert(ZoneInfo(CFG["local_tz"])).utcoffset()
        name = pd.Timestamp(ts).tz_localize("UTC").tz_convert(ZoneInfo(CFG["local_tz"])).tzname()
        return off.total_seconds() / 60, name
    return round(lon / 15) * 60, "local standard time"


POS = {}


def when(ts, sid):
    """'YYYY-MM-DD HH:MM UTC (HH:MM local)' when the station longitude is known."""
    ts = pd.Timestamp(ts)
    p = POS.get(sid, {})
    if p and not np.isnan(p.get("lon", np.nan)):
        off, _ = local_offset_min(ts, p["lon"])
        return f"{ts:%Y-%m-%d %H:%M} UTC ({ts + pd.Timedelta(minutes=off):%H:%M} local)"
    return f"{ts:%Y-%m-%d %H:%M} UTC"


# --------------------------------------------------------------------------
# 2-3. TIMESTAMPS AND CLOCK
# --------------------------------------------------------------------------
def segments_at_backjumps(ts):
    t = ts.values
    cuts = np.flatnonzero(np.diff(t) < np.timedelta64(0, "s")) + 1
    bounds = [0] + list(cuts) + [len(t)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def values_equal(a, b):
    a = a[CHANNELS].to_numpy(float); b = b[CHANNELS].to_numpy(float)
    eq = (np.isclose(a, b, atol=1e-9) | (np.isnan(a) & np.isnan(b))).all(axis=1)
    return eq


def process_time(sid, df, rmc, pos, interval):
    """Return the station frame with corrected UTC timestamps (rows, not yet gridded)."""
    df = df.copy()
    df["seg"] = 0
    segs = segments_at_backjumps(df["ts"])
    keep = np.ones(len(df), bool)
    for k, (a, b) in enumerate(segs):
        df.loc[a:b - 1, "seg"] = k
    # repeated / appended blocks (TS_C03 / TS_E03)
    clock_segs = []
    for k, (a, b) in enumerate(segs[1:], start=1):
        seg = df.iloc[a:b]; prior = df.iloc[:a][keep[:a]].drop_duplicates("ts")
        m = seg.merge(prior, on="ts", suffixes=("", "_p"))
        frac = len(m) / max(len(seg), 1)
        if frac >= 0.9:
            same = values_equal(m[["ts"] + CHANNELS],
                                m[["ts"] + [c + "_p" for c in CHANNELS]].set_axis(["ts"] + CHANNELS, axis=1))
            pct = 100 * same.mean() if len(same) else 0
            day = seg["ts"].min()
            if pct >= 99:
                keep[a:b] = False
                add_flag(sid, "all", seg["ts"].min(), seg["ts"].max(), "repeated block of data", "correct",
                         f"{len(seg)} rows stamped {day:%Y-%m-%d} were appended after {df['ts'].iloc[a - 1]:%Y-%m-%d %H:%M} "
                         f"and are identical to the original rows, so drop the copy{log_ref(sid, df['ts'].iloc[a - 1])}.")
            else:
                clock_segs.append((k, a, b, pct))
        else:
            clock_segs.append((k, a, b, None))

    # clock offsets per data segment: GPS (logger - GPS UTC) and sun lag
    df["offset"] = 0.0
    gps_segs = segments_at_backjumps(rmc["logger"]) if len(rmc) else []
    live = [k for k in range(len(segs)) if keep[segs[k][0]]]
    for k in live:
        a, b = segs[k]
        seg = df.iloc[a:b]
        g = None
        if len(rmc):
            if len(gps_segs) == len(live):
                ga, gb = gps_segs[live.index(k)]
                g = rmc.iloc[ga:gb]
            else:
                g = rmc[(rmc["logger"] >= seg["ts"].min() - pd.Timedelta("1h")) & (rmc["logger"] <= seg["ts"].max() + pd.Timedelta("1h"))]
        if g is not None and len(g) >= 6:
            gg = g.sort_values("logger")
            gg = gg.assign(off=gg["offset_min"].rolling(5, center=True, min_periods=1).median())
            mapped = pd.merge_asof(seg[["ts"]].reset_index(), gg[["logger", "off"]].rename(columns={"logger": "ts"}),
                                   on="ts", direction="nearest")
            df.loc[a:b - 1, "gps_off"] = mapped["off"].values
        else:
            df.loc[a:b - 1, "gps_off"] = np.nan

    lat, lon, elev = pos.get("lat", np.nan), pos.get("lon", np.nan), pos.get("elev", np.nan)
    has_pos = not (np.isnan(lat) or np.isnan(lon))
    step = interval
    df["grp"] = df["seg"].astype(str) + "_" + (df["gps_off"].fillna(0) / step).round().astype(int).astype(str)
    for grp, idx in df[keep].groupby("grp").groups.items():
        sub = df.loc[idx]
        gps_off = sub["gps_off"].median()
        have_gps = not np.isnan(gps_off)
        sun_L, corr = (np.nan, np.nan)
        if len(sub) >= 144 and (has_pos or NET_GHI is not None):
            grid = sub.drop_duplicates("ts").set_index("ts")["ghi_wm2"]
            if has_pos:
                ref_fn = lambda t: clear_sky(t, lat, lon, elev)
            else:  # no position: compare with the other stations' sunlight instead of the computed sun
                ref_fn = lambda t: NET_GHI.reindex(pd.DatetimeIndex(t)).to_numpy(float)
            sun_L, corr = best_lag(grid.index, grid.to_numpy(float), ref_fn)
            if corr < CFG["gps"]["min_corr"]:
                sun_L = np.nan
        t0, t1 = sub["ts"].min(), sub["ts"].max()
        gps_bad = have_gps and abs(gps_off) > CFG["gps"]["max_offset_min"]
        sun_bad = not np.isnan(sun_L) and abs(sun_L) >= CFG["gps"]["solar_only_min"]
        if not (gps_bad or sun_bad):
            continue
        if have_gps and not np.isnan(sun_L) and abs(gps_off - sun_L) <= CFG["gps"]["solar_agree_min"] and gps_bad:
            shift = round(gps_off / step) * step  # TS_C04 / TS_C05
            df.loc[idx, "offset"] = shift
            loc_off, zname = local_offset_min(t0, lon if has_pos else -105)
            cause = ""
            if abs(shift - loc_off) <= 5:
                cause = f", which equals local {zname} (UTC{loc_off / 60:+.0f}) so the logger was reset to local time"
            add_flag(sid, "all", t0 - pd.Timedelta(minutes=shift), t1 - pd.Timedelta(minutes=shift),
                     "logger clock offset", "correct",
                     f"Logger clock is {shift / 60:+.2f} h off GPS time ({len(sub)} rows) and the sunlight peak agrees "
                     f"({sun_L / 60:+.2f} h){cause}; add {-shift / 60:+.2f} h to the rows stamped {t0:%Y-%m-%d %H:%M} to {t1:%Y-%m-%d %H:%M} in the raw file (this row's window is the corrected time){log_ref(sid, t0)}.")
        else:
            df.loc[idx, "drop_clock"] = True  # TS_E04
            gtxt = f"GPS says {gps_off / 60:+.2f} h" if have_gps else "no GPS time"
            stxt = f"sun says {sun_L / 60:+.2f} h" if not np.isnan(sun_L) else "sun check unavailable"
            add_flag(sid, "all", t0, t1, "clock suspect, not verified", "exclude",
                     f"Timestamps look shifted but the two independent clock checks do not agree ({gtxt}, {stxt}), "
                     f"so the true time of these rows is unknown{log_ref(sid, t0)}.")
    if "drop_clock" in df:
        keep &= ~df["drop_clock"].fillna(False).astype(bool).to_numpy()

    # misdated appended blocks that were not explained by a clock offset (TS_E03)
    for k, a, b, pct in clock_segs:
        if pct is not None and keep[a] and df["offset"].iloc[a] == 0:
            keep[a:b] = False
            seg = df.iloc[a:b]
            add_flag(sid, "all", seg["ts"].min(), seg["ts"].max(), "repeated block with different values", "exclude",
                     f"{len(seg)} rows stamped {seg['ts'].min():%Y-%m-%d} were appended after {df['ts'].iloc[a - 1]:%Y-%m-%d %H:%M} "
                     f"but only {pct:.0f}% match the original rows, so their true time is unknown (original rows kept){log_ref(sid, seg['ts'].min())}.")

    df = df[keep].copy()
    df["ts"] = df["ts"] - pd.to_timedelta(df["offset"], unit="min")
    return df


def to_grid(sid, df, interval):
    step = pd.Timedelta(minutes=interval)
    # off-grid timestamps (TS_C08 / TS_E08)
    snapped = df["ts"].dt.round(step)
    off = (df["ts"] - snapped).abs()
    far = off > pd.Timedelta(seconds=60)
    if far.any():
        r = df.loc[far, "ts"]
        add_flag(sid, "all", r.min(), r.max(), "timestamps off the logging grid", "exclude",
                 f"{int(far.sum())} rows are more than 60 s off the {interval}-minute grid, so they cannot be aligned with other stations.")
    df = df[~far].copy(); df["ts"] = snapped[~far]
    # duplicates (TS_C01 / TS_E02)
    dup = df["ts"].duplicated(keep=False)
    if dup.any():
        d = df[dup]
        ident_ts, confl_ts = [], []
        for t, g in d.groupby("ts"):
            (ident_ts if values_equal(g.iloc[[0] * len(g)].reset_index(drop=True), g.reset_index(drop=True)).all() else confl_ts).append(t)
        for lst, issue, action, msg in (
                (ident_ts, "duplicate rows", "correct", "exact duplicate timestamps with identical values; drop the copies"),
                (confl_ts, "conflicting duplicate rows", "exclude", "timestamps appear twice with different values and there is no way to tell which is right")):
            if lst:
                s = pd.Series(1, index=pd.DatetimeIndex(sorted(lst)))
                full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq=step)).notna().to_numpy()
                for i0, i1 in runs(full, CFG["episode_max_gap_rows"]):
                    t0 = s.index.min() + i0 * step; t1 = s.index.min() + i1 * step
                    n = int(((s.index >= t0) & (s.index <= t1)).sum())
                    add_flag(sid, "all", t0, t1, issue, action, f"{n} {msg}{log_ref(sid, t0)}.")
        cf = df["ts"].isin(confl_ts)
        df.loc[cf, CHANNELS] = np.nan
        df = df.drop_duplicates("ts", keep="first")
    df = df.set_index("ts").sort_index()
    grid = pd.date_range(df.index.min(), df.index.max(), freq=step)
    g = df.reindex(grid)
    g["present"] = g.index.isin(df.index)
    for ch in CHANNELS:
        g[ch + "__bad"] = g[ch + "__bad"].astype("boolean").fillna(False).astype(bool) if ch + "__bad" in g else False
    # gaps (TS_E06)
    for i0, i1 in runs(~g["present"].to_numpy()):
        n = i1 - i0 + 1
        if n >= CFG["min_gap_rows"]:
            t0, t1 = grid[i0], grid[i1]
            add_flag(sid, "all", t0, t1, "missing data", "exclude",
                     f"No records for {n * interval / 60:.1f} h ({n} rows missing); the gap is reported, not filled in{log_ref(sid, t0)}.")
    return g


# --------------------------------------------------------------------------
# helpers for per-channel and network checks
# --------------------------------------------------------------------------
def equal_runs(x, min_rows, exempt, max_hole=6):
    """Runs of identical values (length >= min_rows non-NaN rows), bridging NaN holes up to max_hole rows."""
    x = np.asarray(x, float)
    idx = np.flatnonzero(~np.isnan(x))
    out = []
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and x[idx[j + 1]] == x[idx[i]] and idx[j + 1] - idx[j] - 1 <= max_hole:
            j += 1
        if j - i + 1 >= min_rows and not any(x[idx[i]] == e for e in exempt):
            out.append((idx[i], idx[j], x[idx[i]]))
        i = j + 1
    return out


def peers_of(sid, ch, stations, pos):
    others = [s for s in stations if s != sid]
    if ch in CFG["nearest_channels"] and sid in pos and not np.isnan(pos[sid]["lat"]):
        c = CFG["nearest"]
        cand = []
        for s in others:
            if s in pos and not np.isnan(pos[s]["lat"]):
                d = haversine_m(pos[sid]["lat"], pos[sid]["lon"], pos[s]["lat"], pos[s]["lon"]) / 1000
                de = abs(pos[sid]["elev"] - pos[s]["elev"]) if not np.isnan(pos[sid]["elev"]) else 0
                if d <= c["max_km"] and (np.isnan(de) or de <= c["max_elev_m"]):
                    cand.append((d, s))
        cand = [s for _, s in sorted(cand)[: c["k"]]]
        if len(cand) >= 2:
            return cand
    return others


def residual_vs_peers(panel, sid, peers):
    """Median over peers of (station - peer): weather cancels, steps and site offsets remain."""
    d = panel[peers].rsub(panel[sid], axis=0)
    d = d - d.median()  # remove fixed level differences (elevation, siting) per peer
    r = d.median(axis=1)
    r[d.notna().sum(axis=1) < min(2, len(peers))] = np.nan
    return r


STEP = pd.Timedelta(minutes=10)
PER_DAY = 144


def daily(series, min_frac=0.5, how="median", per_day=None):
    per_day = per_day or PER_DAY
    g = series.resample("D")
    val = getattr(g, how)()
    cnt = g.count()
    return val[cnt >= min_frac * per_day]


def split_steps(y, k_mad, min_abs, min_seg, depth=2):
    """Binary segmentation on a daily series; returns list of (split_position, delta, mad)."""
    y = y.dropna()
    v = y.to_numpy(float); n = len(v)
    if n < 2 * min_seg or depth == 0:
        return []
    best = None
    for i in range(min_seg, n - min_seg + 1):  # least-squares two-level fit
        a, b = v[:i], v[i:]
        sse = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, i)
    i = best[1]
    a, b = v[:i], v[i:]
    d = np.median(b) - np.median(a)
    sc = 1.4826 * np.median(np.abs(np.concatenate([a - np.median(a), b - np.median(b)])))
    if abs(d) < max(k_mad * sc, min_abs):
        return []
    left = split_steps(y.iloc[:i], k_mad, min_abs, min_seg, depth - 1)
    right = split_steps(y.iloc[i:], k_mad, min_abs, min_seg, depth - 1)
    return left + [(y.index[i], d, sc, y.iloc[:i], y.iloc[i:])] + right


def hinge_sse(y, start):
    y = y.dropna()
    t = (y.index - y.index[0]).days.to_numpy(float); v = y.to_numpy(float)
    t0 = (pd.Timestamp(start) - y.index[0]).days
    A = np.column_stack([np.ones_like(t), np.maximum(t - t0, 0)])
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return ((A @ coef - v) ** 2).sum(), coef


def wind_unit_steps(sid, panel_w, peers):
    """Steps in a station's wind/neighbour ratio; decides the faulty side and the unit factor."""
    x = panel_w[sid]; ref = panel_w[peers].median(axis=1)
    lr_ = np.log((x / ref).where((ref >= 5) & (x > 0)))
    dr = daily(lr_, 0.1)
    out = []
    for day, d, sc, before, after in split_steps(dr, 4, CFG["ratio_step_min"], CFG["step_min_days"], depth=1):
        tchg = refine_change(lr_, day, None)
        lb, la = float(np.median(before)), float(np.median(after))
        faulty_after = abs(la) >= abs(lb)  # the side further from the neighbours is the faulty one
        seg = after if faulty_after else before
        r_bad, r_good = (math.exp(la), math.exp(lb)) if faulty_after else (math.exp(lb), math.exp(la))
        fac = r_good / r_bad
        match = next(((n, f) for n, f in CFG["unit_factors"].items() if abs(fac - f) / f <= CFG["factor_tol"]), None)
        out.append(dict(tchg=tchg, fac=fac, r_bad=r_bad, r_good=r_good, match=match,
                        stable=mad(seg.to_numpy()) <= 0.35 and len(seg) >= 2,
                        t0=tchg if faulty_after else x.first_valid_index(),
                        t1=x.last_valid_index() if faulty_after else tchg - STEP,
                        side=f"from {when(tchg, sid)}" if faulty_after else f"until {when(tchg, sid)}"))
    return out


def fit_hinge(y, min_before=5, min_after=5):
    """Flat-then-linear fit on a daily series; returns (start, base, slope_per_day, total_rise, resid_sd)."""
    y = y.dropna()
    if len(y) < min_before + min_after:
        return None
    t = (y.index - y.index[0]).days.to_numpy(float); v = y.to_numpy(float)
    best = None
    for i in range(min_before, len(v) - min_after + 1):
        x = np.maximum(t - t[i], 0)
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        sse = ((A @ coef - v) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, i, coef)
    sse, i, (base, slope) = best
    rise = slope * (t[-1] - t[i])
    sd = math.sqrt(sse / max(len(v) - 3, 1))
    return y.index[i], base, slope, rise, sd


def refine_change(resid, day, interval):
    """Pick the 10-minute change time within +/- 1 day of a daily split by a two-level fit."""
    w = resid[day - pd.Timedelta("1D"): day + pd.Timedelta("1D")].dropna()
    if len(w) < 12:
        return day
    v = w.to_numpy(); best = (np.inf, 0)
    for i in range(6, len(v) - 6):
        sse = ((v[:i] - np.median(v[:i])) ** 2).sum() + ((v[i:] - np.median(v[i:])) ** 2).sum()
        if sse < best[0]:
            best = (sse, i)
    return w.index[best[1]]


def deviation(series, window=13):
    med = series.rolling(window, center=True, min_periods=window // 2).median()
    return series - med


def corroborated(panel_dev, peers, t0, t1, sign, mag):
    lag = pd.Timedelta(minutes=CFG["peer_lag_min"])
    seen = tot = 0
    for p in peers:
        w = panel_dev[p][t0 - lag: t1 + lag].dropna()
        if len(w) == 0:
            continue
        tot += 1
        if ((np.sign(w) == sign) & (w.abs() >= 0.5 * mag)).any():
            seen += 1
    return tot > 0 and seen / tot >= CFG["corroboration_fraction"], seen, tot


def chinook(g, t0, t1):
    c = CFG["chinook"]; h = pd.Timedelta(hours=c["hours"])
    w = g[t0 - h: t1 + h]
    if w["wind_kmh"].max() < c["wind"]:
        return False
    t = w["temp_c"].dropna(); r = w["rh_pct"].dropna()
    if len(t) < 3 or len(r) < 3:
        return False
    rise = (t - t.cummin()).max()
    fall = (r.cummax() - r).max()
    return rise >= c["dtemp"] and fall >= c["drh"]


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python check.py <pack_dir>")
    root, datadir = resolve_pack(sys.argv[1])
    stations_meta = read_stations(root)
    global LOG
    LOG = read_log(root)
    files = sorted(datadir.glob("*.csv"))
    files = [f for f in files if f.name.lower() != "stations.csv"]
    if not files:
        sys.exit(f"no station CSV files found in {datadir}")

    # --- structure (ST_*)
    names = {f.stem.upper(): f.stem for f in files}
    for sid in stations_meta:
        if sid.upper() not in names:
            warn(f"{sid} listed in stations.csv but has no data file")
            PENDING.append((sid, "no data file", "Station is listed in stations.csv but no data file was supplied."))
    raw = {}
    for f in files:
        sid = f.stem
        d = read_station_csv(sid, f)
        if d is None or len(d) == 0:
            continue
        raw[sid] = d

    if raw:
        p0 = min(d["ts"].min() for d in raw.values()); p1 = max(d["ts"].max() for d in raw.values())
        for sid, issue, note in PENDING:
            add_flag(sid, "all", p0, p1, issue, "exclude", note)
    # --- GPS and positions (metadata)
    gpsdir = root / "gps"
    pos, rmc_all = {}, {}
    for sid, d in raw.items():
        meta = stations_meta.get(sid, stations_meta.get(sid.upper(), {}))
        p = dict(lat=meta.get("lat", np.nan), lon=meta.get("lon", np.nan), elev=meta.get("elev", np.nan), src="sheet")
        gf = gpsdir / f"{sid}.nmea"
        rmc = pd.DataFrame()
        if gf.exists():
            rmc, gga, nbad = read_gps(gf)
            if len(gga) >= 10:
                glat, glon, galt = gga["lat"].median(), gga["lon"].median(), gga["alt"].median()
                jit = np.percentile(haversine_m(glat, glon, gga["lat"].to_numpy(), gga["lon"].to_numpy()), 95)
                t0, t1 = d["ts"].min(), d["ts"].max()
                if np.isnan(p["lat"]):
                    p.update(lat=glat, lon=glon, elev=galt if np.isnan(p["elev"]) else p["elev"], src="gps")
                    warn(f"{sid}: not in stations.csv, using GPS position {glat:.4f}, {glon:.4f} and altitude {galt:.0f} m")
                else:
                    dist = haversine_m(p["lat"], p["lon"], glat, glon)
                    alt_ok = not np.isnan(p["elev"]) and abs(galt - p["elev"]) <= CFG["gps"]["alt_tol_m"]
                    if dist > CFG["gps"]["pos_max_m"]:  # MD_C01
                        if alt_ok and jit <= CFG["gps"]["jitter_max_m"]:
                            add_flag(sid, "metadata", t0, t1, "install-sheet position wrong", "correct",
                                     f"GPS puts the station {dist / 1000:.1f} km from the install-sheet position "
                                     f"(sheet {p['lat']:.4f}, {p['lon']:.4f}; GPS {glat:.4f}, {glon:.4f}, jitter {jit:.0f} m) and the GPS altitude "
                                     f"{galt:.0f} m matches the sheet elevation, so use the GPS position for this station.")
                            p.update(lat=glat, lon=glon, src="gps")
                        else:
                            add_flag(sid, "metadata", t0, t1, "station position unresolved", "exclude",
                                     f"GPS and install sheet disagree by {dist / 1000:.1f} km and the altitude does not settle which is right, so the position is not trusted.")
                    if not np.isnan(p["elev"]) and abs(galt - p["elev"]) > CFG["gps"]["alt_tol_m"]:  # MD_C02
                        pmed = d["pressure_hpa"].median()
                        h_p = (1 - (pmed / 1013.25) ** (1 / 5.25588)) / 2.25577e-5 if pmed > 0 else np.nan
                        add_flag(sid, "metadata", t0, t1, "elevation mismatch", "keep" if abs(h_p - p["elev"]) < abs(h_p - galt) else "correct",
                                 f"Sheet elevation {p['elev']:.0f} m, GPS altitude {galt:.0f} m and pressure-implied about {h_p:.0f} m disagree; "
                                 f"the value closer to the pressure-implied height is used.", conf="low")
                        if abs(h_p - galt) < abs(h_p - p["elev"]):
                            p["elev"] = galt
            if nbad:
                warn(f"{sid}: {nbad} GPS sentences failed checksum and were ignored")
        else:
            warn(f"{sid}: no GPS file, clock errors can only be excluded, not corrected")
        pos[sid] = p
        POS[sid] = p
        rmc_all[sid] = rmc

    # network sunlight (median of all stations), used for clock checks when a position is unknown
    global NET_GHI
    NET_GHI = pd.DataFrame({sid: d.drop_duplicates("ts").set_index("ts")["ghi_wm2"] for sid, d in raw.items()}).median(axis=1)
    # --- time handling and grid
    grids = {}
    for sid, d in raw.items():
        meta = stations_meta.get(sid, {})
        diffs = d["ts"].diff().dt.total_seconds().div(60)
        modal = diffs[diffs > 0].mode()
        interval = int(modal.iloc[0]) if len(modal) else 10
        if not np.isnan(meta.get("interval", np.nan)) and int(meta["interval"]) != interval:
            warn(f"{sid}: sheet interval {meta['interval']} min, data {interval} min; using data")
        d2 = process_time(sid, d, rmc_all[sid], pos[sid], interval)
        g = to_grid(sid, d2, interval)
        inst = meta.get("installed")
        if inst is not None and not pd.isna(inst) and g.index.min() < inst:  # TS_E07
            add_flag(sid, "all", g.index.min(), min(inst, g.index.max()), "data before install date", "exclude",
                     f"Rows start before the recorded install date {inst:%Y-%m-%d}, so they are bench tests or another site.")
            g = g[g.index >= inst]
        grids[sid] = g
    ivals = {sid: int(pd.Series(np.diff(g.index.values) / np.timedelta64(1, "m")).mode().iloc[0]) if len(g) > 1 else 10 for sid, g in grids.items()}
    interval = int(pd.Series(list(ivals.values())).mode().iloc[0])
    global STEP, PER_DAY
    STEP = pd.Timedelta(minutes=interval); PER_DAY = 1440 // interval
    stations = sorted(grids)
    for sid, iv in ivals.items():
        if iv != interval:
            warn(f"{sid} logs every {iv} min but the network every {interval} min; only its rows on the {interval}-minute grid are checked")
            add_flag(sid, "metadata", grids[sid].index.min(), grids[sid].index.max(), "different logging interval", "exclude",
                     f"Station logs every {iv} minutes while the rest of the network logs every {interval}, so its readings could only be partly compared and checked.")
    full_index = pd.date_range(min(g.index.min() for g in grids.values()),
                               max(g.index.max() for g in grids.values()), freq=STEP)
    for sid in stations:
        grids[sid] = grids[sid].reindex(full_index)
        grids[sid]["present"] = grids[sid]["present"].fillna(False).astype(bool)

    # working copies with excluded values removed as we go
    work = {sid: grids[sid][CHANNELS].astype(float).copy() for sid in stations}
    elev_sun = {}
    cs = {}
    for sid in stations:
        p = pos[sid]
        if not np.isnan(p["lat"]):
            elev_sun[sid] = pd.Series(sun_elev(full_index, p["lat"], p["lon"]), index=full_index)
            cs[sid] = pd.Series(clear_sky(full_index, p["lat"], p["lon"], p["elev"]), index=full_index)

    def flag_mask(sid, ch, mask, issue, action, note_fn, conf="high", blank=True, gap=None):
        mask = np.asarray(mask, bool)
        for i0, i1 in runs(mask, CFG["episode_max_gap_rows"] if gap is None else gap):
            t0, t1 = full_index[i0], full_index[i1]
            sl = slice(i0, i1 + 1)
            add_flag(sid, ch, t0, t1, issue, action, note_fn(sl, t0, t1), conf)
            if blank and action == "exclude":
                m = np.zeros(len(full_index), bool); m[sl] = mask[sl]
                work[sid].loc[m, ch] = np.nan

    # --- stage A: parse, missing cells, error codes, range (U01, U12, U02, U03)
    for sid in stations:
        g = grids[sid]; w = work[sid]
        el = pos[sid]["elev"]
        for ch in CHANNELS:
            u = UNITS[ch]
            if g.get(ch + "__missingcol") is not None and g[ch + "__missingcol"].fillna(False).any():
                add_flag(sid, ch, g.index[g["present"]].min(), g.index[g["present"]].max(), "channel column missing", "exclude",
                         f"Column {ch} is missing from the station file, so there is no data for this channel.")
                continue
            bad = g[ch + "__bad"].fillna(False).astype(bool).to_numpy()
            flag_mask(sid, ch, bad, "unreadable values", "exclude",
                      lambda sl, a, b: f"{int(bad[sl].sum())} values could not be read as numbers.")
            blankc = (g["present"] & w[ch].isna() & ~g[ch + "__bad"].fillna(False).astype(bool)).to_numpy()
            for i0, i1 in runs(blankc):
                if i1 - i0 + 1 >= 3:
                    m = np.zeros(len(blankc), bool); m[i0:i1 + 1] = True
                    flag_mask(sid, ch, m, "sensor dropout (blank values)", "exclude",
                              lambda sl, a, b: f"{ch} is blank for {(sl.stop - sl.start) * interval / 60:.1f} h while the logger kept recording; not filled in.")
            x = w[ch]
            # sentinels
            sent = set(CFG["global_sentinels"]) | set(CFG["sentinels"].get(ch, []))
            med = x.rolling(13, center=True, min_periods=5).median()
            is_s = x.isin(sent) & ((x - med).abs() > CFG["sentinel_min_jump"][ch])
            if is_s.any():
                for i0, i1 in runs(is_s.to_numpy()):
                    if i1 - i0 + 1 > CFG["sentinel_max_run"]:
                        continue
                    t0, t1 = full_index[i0], full_index[i1]
                    v = x.iloc[i0]; around = med.iloc[i0]
                    add_flag(sid, ch, t0, t1, "error code value", "exclude",
                             f"Isolated reading of {v:g} {u} (a common sensor error code) while surrounding readings were about {around:.1f} {u}; treat as missing.")
                    w.iloc[i0:i1 + 1, w.columns.get_loc(ch)] = np.nan
            x = w[ch]
            # physical range
            if ch == "temp_c":
                lo, hi = next((a, b) for m_, a, b in CFG["temp_range_by_elev"] if (0 if np.isnan(el) else el) <= m_)
            elif ch == "pressure_hpa":
                if np.isnan(el):
                    lo, hi = 300, 1100
                else:
                    e = 1013.25 * (1 - 2.25577e-5 * el) ** 5.25588
                    lo, hi = e - CFG["pressure_tol_hpa"], e + CFG["pressure_tol_hpa"]
            else:
                lo, hi = CFG["range"][ch]
            out = ((x < lo) | (x > hi)).to_numpy()
            if ch == "rh_pct":
                out = (x < 0).to_numpy(); lo, hi = 0, 100
            if out.any():
                flag_mask(sid, ch, out, "physically impossible values", "exclude",
                          lambda sl, a, b: f"{int(out[sl].sum())} readings outside the possible range {lo:.0f} to {hi:.0f} {u} (extreme {x.iloc[sl].loc[out[sl]].iloc[0] if out[sl].any() else np.nan:.1f}).")

    # --- stage B: humidity ceiling, stuck, spikes, sun checks, dew point
    panel = {ch: pd.DataFrame({s: work[s][ch] for s in stations}) for ch in CHANNELS}
    for sid in stations:
        g = grids[sid]; w = work[sid]
        es = elev_sun.get(sid)
        clear = (w["ghi_wm2"] / cs[sid]).where(es >= 10) if sid in cs else pd.Series(np.nan, index=full_index)
        # humidity above 100 and pinned at the ceiling (RH_E01, RH_E02, RH_C02, RH_K01)
        rh = w["rh_pct"]
        rain_near = w["rain_mm"].rolling(13, center=True, min_periods=1).max() > 0
        peers_rh = panel["rh_pct"].drop(columns=sid)
        peers_wet = (peers_rh >= 97).sum(axis=1) >= 0.5 * peers_rh.notna().sum(axis=1).clip(lower=1)
        saturated = rain_near | (clear < 0.3) | peers_wet
        over = (rh > 100).to_numpy()
        high = (rh >= CFG["rh_pinned"]["bound"]).to_numpy()
        for i0, i1 in runs(high, 12):  # episodes near the ceiling, gaps up to 2 h merged
            sl = slice(i0, i1 + 1)
            t0, t1 = full_index[i0], full_index[i1]
            n = i1 - i0 + 1; hrs = n * interval / 60
            n_over = int(over[sl].sum()); s_frac = saturated.iloc[sl].mean()
            kk = clear.iloc[sl].median()
            if s_frac >= 0.5:
                if n_over and n_over <= CFG["rh_overshoot_max_run"]:
                    add_flag(sid, "rh_pct", t0, t1, "humidity slightly above 100% in fog/rain", "correct",
                             f"{n_over} readings of up to {rh.iloc[sl].max():.0f}% during rain or fog; clip them to 100%.")
                elif hrs >= 6 and n_over == 0:
                    add_flag(sid, "rh_pct", t0, t1, "humidity at 100% in rain or fog", "keep",
                             f"Humidity stayed at or near 100% for {hrs:.0f} h while it was raining, cloudy or neighbouring stations were also saturated; real saturation.")
                elif n_over:
                    add_flag(sid, "rh_pct", t0, t1, "humidity above 100%", "exclude",
                             f"{n_over} readings above 100% (max {rh.iloc[sl].max():.0f}%), too many to be sensor overshoot in fog.")
                    work[sid].iloc[i0:i1 + 1, w.columns.get_loc("rh_pct")] = np.nan
                continue
            if hrs < 6 and n_over == 0:
                continue
            note = (f"Humidity stuck at or above 99.5% for {hrs:.0f} h" + (f" with {n_over} readings above 100% (max {rh.iloc[sl].max():.0f}%)" if n_over else "")
                    + (f" while the sky was mostly clear (clearness {kk:.2f})" if not np.isnan(kk) else "") + f" and no rain nearby, so the sensor is saturated or wet{log_ref(sid, t0, 4, "rh_pct")}.")
            add_flag(sid, "rh_pct", t0, t1, "humidity sensor saturated", "exclude", note)
            work[sid].iloc[i0:i1 + 1, w.columns.get_loc("rh_pct")] = np.nan

        # stuck sensors (U04)
        for ch in CHANNELS:
            min_rows, exempt, pmin = CFG["stuck"][ch]
            x = work[sid][ch]
            peers = peers_of(sid, ch, stations, pos)
            ref = panel[ch][peers].median(axis=1)
            for i0, i1, v in equal_runs(x.to_numpy(), min_rows, exempt):
                sl = slice(i0, i1 + 1)
                if ch == "ghi_wm2" and es is not None and es.iloc[sl].mean() < 5:
                    continue
                if ch == "wind_dir_deg" and (work[sid]["wind_kmh"].iloc[sl] >= 5).mean() < 0.8:
                    continue  # direction legitimately rests in calm
                if ch == "rain_mm" and (panel["rain_mm"][peers].iloc[sl] > 0).any(axis=1).mean() > 0.3:
                    continue
                rstd = ref.iloc[sl].std()
                if pmin > 0 and not (rstd >= pmin):
                    continue
                t0, t1 = full_index[i0], full_index[i1]
                hrs = (i1 - i0 + 1) * interval / 60
                add_flag(sid, ch, t0, t1, "stuck sensor", "exclude",
                         f"{NICE[ch]} stuck at exactly {v:g} {UNITS[ch]} for {hrs:.1f} h ({i1 - i0 + 1} rows) while neighbouring stations varied (std {rstd:.2f}){log_ref(sid, t0, 2, ch)}.")
                work[sid].iloc[i0:i1 + 1, work[sid].columns.get_loc(ch)] = np.nan
        # sun checks (GH_E02, GH_E03, GH_E04)
        if es is not None:
            x = work[sid]["ghi_wm2"]
            es_prev = es.shift(1)  # readings are 10-min averages: use the sun at both interval ends
            night = ((x > 20) & (es < -5) & (es_prev < -5)).to_numpy()
            for i0, i1 in runs(night, 2):
                if night[i0:i1 + 1].sum() >= 2:
                    m = np.zeros(len(night), bool); m[i0:i1 + 1] = night[i0:i1 + 1]
                    flag_mask(sid, "ghi_wm2", m, "sunlight at night", "exclude",
                              lambda sl, a, b: f"{int(night[sl].sum())} readings above 20 W/m2 while the sun was more than 5 deg below the horizon.", gap=2)
            zero = ((x == 0) & (es >= 15)).to_numpy()
            for i0, i1 in runs(zero):
                if i1 - i0 + 1 >= 6:
                    m = np.zeros(len(zero), bool); m[i0:i1 + 1] = True
                    flag_mask(sid, "ghi_wm2", m, "no sunlight in daytime", "exclude",
                              lambda sl, a, b: f"Sunlight read 0 W/m2 for {(sl.stop - sl.start) * interval / 60:.1f} h with the sun well above the horizon, so the sensor was covered or disconnected{log_ref(sid, a, 2, "ghi_wm2")}.")
            ceil = ((x > 1.3 * cs[sid] + 50) & (es >= 10)).to_numpy()
            for i0, i1 in runs(ceil, 1):
                if ceil[i0:i1 + 1].sum() >= 3:
                    m = np.zeros(len(ceil), bool); m[i0:i1 + 1] = ceil[i0:i1 + 1]
                    flag_mask(sid, "ghi_wm2", m, "sunlight above clear-sky limit", "exclude",
                              lambda sl, a, b: f"Readings up to {x.iloc[sl].max():.0f} W/m2 exceed 1.3 times the clear-sky maximum ({cs[sid].iloc[sl].max():.0f} W/m2).")
        # dew point above temperature (XC_E01)
        T, R = work[sid]["temp_c"], work[sid]["rh_pct"].clip(upper=100)
        gm = np.log(R / 100) + 17.62 * T / (243.12 + T)
        td = 243.12 * gm / (17.62 - gm)
        bad = (td > T + 0.5).to_numpy()
        for i0, i1 in runs(bad, 2):
            if bad[i0:i1 + 1].sum() >= 3:
                m = np.zeros(len(bad), bool); m[i0:i1 + 1] = bad[i0:i1 + 1]
                flag_mask(sid, "rh_pct", m, "dew point above air temperature", "exclude",
                          lambda sl, a, b: "Humidity and temperature together give a dew point above the air temperature, which is physically impossible.")

    # spikes (U05) with keep overrides (peers saw it, or downslope windstorm)
    panel = {ch: pd.DataFrame({s: work[s][ch] for s in stations}) for ch in CHANNELS}
    devs = {ch: panel[ch].apply(deviation) for ch in CFG["spike"]}
    for sid in stations:
        for ch, (win, nsig, mins, maxstep) in CFG["spike"].items():
            x = work[sid][ch]
            med = x.rolling(win, center=True, min_periods=win // 2).median()
            sc = (x - med).abs().rolling(win, center=True, min_periods=win // 2).median() * 1.4826
            dev = x - med
            cand = (dev.abs() > nsig * sc.clip(lower=mins)) & (x.diff().abs() > maxstep * 0.5)
            cand |= (x.diff().abs() > maxstep) & (x.diff(-1).abs() > maxstep)
            for i0, i1 in runs(cand.to_numpy(), 1):
                if i1 - i0 + 1 > CFG["spike_max_rows"]:
                    continue
                t0, t1 = full_index[i0], full_index[i1]
                sl = slice(i0, i1 + 1)
                k = int(np.nanargmax(dev.iloc[sl].abs().to_numpy())) + i0
                mag, sign = abs(dev.iloc[k]), np.sign(dev.iloc[k])
                if np.isnan(mag) or mag == 0:
                    continue
                peers = peers_of(sid, ch, stations, pos)
                ok, seen, tot = corroborated(devs[ch], peers, t0, t1, sign, mag)
                if ok:
                    add_flag(sid, ch, t0, t1, "sharp change seen by neighbours", "keep",
                             f"Jump of {dev.iloc[k]:+.1f} {UNITS[ch]} that {seen} of {tot} neighbouring stations also recorded within 3 h; real weather.")
                elif ch in ("temp_c", "rh_pct", "wind_kmh") and chinook(work[sid], t0, t1):
                    add_flag(sid, ch, t0, t1, "downslope windstorm", "keep",
                             f"Jump of {dev.iloc[k]:+.1f} {UNITS[ch]} came with strong wind, warming and drying at the same time, the signature of a local downslope windstorm; real weather.")
                else:
                    add_flag(sid, ch, t0, t1, "spike", "exclude",
                             f"Isolated jump to {x.iloc[k]:.1f} {UNITS[ch]} ({dev.iloc[k]:+.1f} from the surrounding readings) that no neighbouring station saw.")
                    work[sid].iloc[i0:i1 + 1, work[sid].columns.get_loc(ch)] = np.nan

    # --- stage C: network comparisons
    panel = {ch: pd.DataFrame({s: work[s][ch] for s in stations}) for ch in CHANNELS}
    # wind reference: undo other stations' unit errors first so one bad neighbour cannot distort the ratios
    wind_ref = panel["wind_kmh"].copy()
    for s_ in stations:
        for st in wind_unit_steps(s_, panel["wind_kmh"], peers_of(s_, "wind_kmh", stations, pos)):
            if st["match"] and st["stable"]:
                wind_ref.loc[st["t0"]:st["t1"], s_] *= st["match"][1]
    # rain reference with every station's implausible bursts removed (order-independent)
    rain_ref = panel["rain_mm"].copy()
    for s_ in stations:
        pr = [p for p in peers_of(s_, "rain_mm", stations, pos)]
        pm = panel["rain_mm"][pr].max(axis=1).rolling(13, center=True, min_periods=1).max()
        burst = panel["rain_mm"][s_] > np.maximum(CFG["rain_intensity_mult"] * pm, CFG["rain_intensity_floor"])
        rain_ref.loc[burst, s_] = np.nan
    for sid in stations:
        for ch in ("pressure_hpa", "temp_c"):
            peers = peers_of(sid, ch, stations, pos)
            if len(peers) < 2:
                continue
            res = residual_vs_peers(panel[ch], sid, peers)
            if ch == "temp_c" and sid in elev_sun:
                res = res.where(elev_sun[sid] >= 10)  # daytime only: night inversions
                dres = daily(res, 0.25)
            else:
                dres = daily(res)
            k_mad, min_abs = CFG["step"][ch]
            steps = split_steps(dres, k_mad, min_abs, CFG["step_min_days"])
            for day, d, sc, before, after in steps:
                tchg = refine_change(res, day, interval)
                # faulty side: after a logged visit for this channel, else the shorter segment
                faulty_after = log_near(sid, tchg, 1, ch) or len(after) <= len(before)
                seg = after if faulty_after else before
                stable = mad(seg.to_numpy()) <= 0.5 * abs(d) and len(seg) >= CFG["step_min_days"]
                err = d if faulty_after else -d  # how far the faulty segment reads above the good one
                t0 = tchg if faulty_after else res.first_valid_index()
                t1 = (seg.index[-1] + pd.Timedelta("1D") - STEP) if faulty_after else tchg - STEP
                t1 = min(t1, work[sid][ch].last_valid_index())
                u = UNITS[ch]
                fix = f"subtract {err:.1f} {u}" if err > 0 else f"add {-err:.1f} {u}"
                side = f"from {when(tchg, sid)}" if faulty_after else f"until {when(tchg, sid)}"
                lr = log_ref(sid, tchg, 2, ch)
                if stable:
                    add_flag(sid, ch, t0, t1, "calibration offset (step)", "correct",
                             f"{NICE[ch]} reads {abs(err):.1f} {u} too {'high' if err > 0 else 'low'} against neighbouring stations {side}, steady over {len(seg)} days; {fix} for readings in this window{lr}.")
                else:
                    add_flag(sid, ch, t0, t1, "unstable offset", "exclude",
                             f"{NICE[ch]} is off by about {err:+.1f} {u} against neighbours {side} but the offset is not steady, so it cannot be corrected{lr}.")
            if ch == "temp_c" and not steps and len(dres) >= 7:
                lvl = panel[ch][peers].rsub(panel[ch][sid], axis=0).median(axis=1)
                if sid in elev_sun:
                    lvl = lvl.where(elev_sun[sid] >= 10)
                m = float(lvl.median())
                dl = daily(lvl, 0.25)
                if abs(m) >= CFG["site_temp_keep_c"]:
                    exp_txt = ""
                    if not np.isnan(pos[sid]["elev"]):
                        pe = np.nanmedian([pos[p]["elev"] for p in peers])
                        exp_txt = f", in line with its elevation ({pos[sid]['elev'] - pe:+.0f} m vs neighbours, about {-6.5 * (pos[sid]['elev'] - pe) / 1000:+.1f} C expected)"
                    add_flag(sid, ch, dres.index[0], dres.index[-1] + pd.Timedelta("1D") - STEP,
                             "site colder or warmer than neighbours", "keep",
                             f"Daytime temperature runs {m:+.1f} C against neighbouring stations (daily {dl.min():+.0f} to {dl.max():+.0f} C, changing with the weather rather than in a sensor-like step){exp_txt}; real site climate.")

        # daytime-only bias (TC_E05): sunlit readings drift away from neighbours while nights stay fine
        if sid in elev_sun:
            peers = peers_of(sid, "temp_c", stations, pos)
            rr = residual_vs_peers(panel["temp_c"], sid, peers)
            dday = daily(rr.where(elev_sun[sid] >= 30), 0.1)
            dnight = daily(rr.where(elev_sun[sid] < -5), 0.2)
            dn = (dday - dnight).dropna()
            hinge = fit_hinge(dn, min_before=5, min_after=5)
            if hinge is not None:
                start, base, slope, rise, sd = hinge
                nb, na = dnight[:start].median(), dnight[start:].median()
                if rise >= 2.0 and rise >= 3 * sd and abs(na - nb) <= 0.75:
                    # test a logged visit for this sensor (up to 3 weeks earlier) as the start: use it if it fits almost as well
                    best_sse, _ = hinge_sse(dn, start)
                    for e in LOG:
                        if (e["sid"] == sid and any(w in e["text"].lower() for w in LOG_WORDS["temp_c"])
                                and pd.Timedelta(0) <= start - e["date"] <= pd.Timedelta(days=21) and e["date"] > dn.index[0]):
                            sse_log, (b_log, s_log) = hinge_sse(dn, e["date"])
                            if sse_log <= 1.1 * best_sse and s_log > 0:
                                start, base, slope = e["date"], b_log, s_log
                    wk = (dn[start:] - base).resample("7D").median()
                    end = work[sid]["temp_c"].last_valid_index()
                    add_flag(sid, "temp_c", start, end, "daytime overheating", "exclude",
                             f"From {start:%Y-%m-%d} sunlit readings run warmer than neighbouring stations by a growing margin "
                             f"(weekly {', '.join(f'{v:+.1f}' for v in wk.dropna())} C, about {slope:+.2f} C per day) while night readings still agree, "
                             f"so daytime temperatures and daily maxima are too high; exclude daytime readings (nights can be kept){log_ref(sid, start, 3, 'temp_c')}.")

        # wind speed ratio (WS_C01, WS_E04, WS_K01)
        peers = peers_of(sid, "wind_kmh", stations, pos)
        x = panel["wind_kmh"][sid]
        steps = wind_unit_steps(sid, pd.concat([wind_ref.drop(columns=sid), x], axis=1), peers)
        ratio = (x / wind_ref[peers].median(axis=1)).where(wind_ref[peers].median(axis=1) >= 5)
        dr = daily(np.log(ratio.where(ratio > 0)), 0.1)
        for st in steps:
            lr = log_ref(sid, st["tchg"], 2, "wind_kmh")
            what = f"Wind speed reads {st['r_bad']:.2f} times the neighbours' {st['side']} against {st['r_good']:.2f} otherwise, a factor of {st['fac']:.2f}"
            if st["match"] and st["stable"]:
                n, f = st["match"]
                add_flag(sid, "wind_kmh", st["t0"], st["t1"], "wind speed unit change", "correct",
                         f"{what} that best matches the sensor reporting {n} instead of km/h; multiply readings in this window by {f:g}{lr}.")
            else:
                add_flag(sid, "wind_kmh", st["t0"], st["t1"], "wind speed scale change", "exclude",
                         f"{what} that matches no unit or is not steady, so it cannot be corrected{lr}.")
        if not steps and len(dr) >= 7:
            r = float(np.exp(np.median(dr)))
            lo, hi = CFG["site_wind_ratio_band"]
            if r < lo or r > hi:
                add_flag(sid, "wind_kmh", dr.index[0], dr.index[-1] + pd.Timedelta("1D") - STEP,
                         "site windier or calmer than neighbours", "keep",
                         f"Wind runs {r:.2f} times the neighbouring stations for the whole period with no step, which reflects how exposed the site is; real.")

        # wind direction rotation (WD_C02)
        peers = peers_of(sid, "wind_dir_deg", stations, pos)
        D = panel["wind_dir_deg"]; S = panel["wind_kmh"]
        rad = np.radians(D[peers].where(S[peers] >= 5))
        refd = np.degrees(np.arctan2(np.sin(rad).mean(axis=1), np.cos(rad).mean(axis=1)))
        dd = ((D[sid] - refd + 180) % 360 - 180).where(S[sid] >= 5)
        ddd = daily(dd, 0.1)
        for day, d, sc, before, after in split_steps(ddd, *CFG["step"]["wind_dir_deg"], CFG["step_min_days"], depth=1):
            tchg = refine_change(dd, day, interval)
            stable = mad(after.to_numpy()) <= 0.5 * abs(d)
            add_flag(sid, "wind_dir_deg", tchg, D[sid].last_valid_index(),
                     "wind vane rotated" if stable else "wind direction offset unstable", "correct" if stable else "exclude",
                     (f"Wind direction turned {d:+.0f} deg against neighbouring stations at {tchg:%Y-%m-%d %H:%M} and stayed there; subtract {d:.0f} deg (mod 360){log_ref(sid, tchg, 2, "wind_dir_deg")}."
                      if stable else f"Wind direction shifted about {d:+.0f} deg against neighbours at {tchg:%Y-%m-%d %H:%M} but not steadily, so it cannot be corrected{log_ref(sid, tchg, 2, "wind_dir_deg")}."),
                     conf="low")

        # rain: blocked gauge (RN_E04) then impossible amounts (RN_E02)
        peers = peers_of(sid, "rain_mm", stations, pos)
        R = rain_ref          # neighbours, with their own bursts removed
        x = panel["rain_mm"][sid]  # this station as recorded
        pmax = R[peers].max(axis=1).rolling(13, center=True, min_periods=1).max()
        thr = np.maximum(CFG["rain_intensity_mult"] * pmax, CFG["rain_intensity_floor"])
        rhv = work[sid]["rh_pct"]; sunny = (work[sid]["ghi_wm2"] / cs[sid] >= 0.6) if sid in cs else (work[sid]["ghi_wm2"] >= 400)
        heavy = (((x > thr) & ((rhv < 70) | sunny)) | (x > CFG["range"]["rain_mm"][1])).to_numpy(copy=True)
        ds = x.resample("D").sum(min_count=72)
        dref = R[peers].resample("D").sum(min_count=72).median(axis=1)
        c = CFG["rain_undercatch"]
        wetday = dref >= 3
        lowday = wetday & (ds < 0.2 * dref)
        lv = lowday.reindex(ds.index).fillna(False).to_numpy()
        # allow dry days between missed wet days
        for i0, i1 in runs(lv, 3):
            days = ds.index[i0:i1 + 1]
            refsum, stsum = dref[days].sum(), ds[days].sum()
            if refsum < c["min_ref_mm"] or wetday[days].sum() < c["min_wet_days"]:
                continue
            t0 = days[0]; t1 = days[-1] + pd.Timedelta("1D") - STEP
            prev = x[:t0 - pd.Timedelta("10min")]
            last_wet = prev[prev > 0].last_valid_index()
            rel_note = ""
            after = pd.Series(heavy, index=full_index)[t1: t1 + pd.Timedelta("3D")]
            if after.any():
                rel = after[after].index
                r0, r1 = rel.min(), rel.max()
                t1 = r1
                rel_note = (f", then released {x[r0:r1].sum():.1f} mm within {(r1 - r0).total_seconds() / 60 + 10:.0f} minutes at "
                            f"{r0:%Y-%m-%d %H:%M} when it was cleared")
                heavy[(full_index >= r0) & (full_index <= r1)] = False
            if rel_note:
                rel_note = rel_note.replace(f"at {r0:%Y-%m-%d %H:%M}", f"at {when(r0, sid)}")
            add_flag(sid, "rain_mm", t0, t1, "rain gauge blocked", "exclude",
                     f"Gauge recorded {stsum:.1f} mm on {int(wetday[days].sum())} rainy days when nearby stations got a median of {refsum:.1f} mm{rel_note}, "
                     f"so both the totals and the timing of rain here are wrong{log_ref(sid, t1, 2, "rain_mm")}.")
            work[sid].loc[t0:t1, "rain_mm"] = np.nan
        for i0, i1 in runs(heavy, 2):
            sl = slice(i0, i1 + 1); t0, t1 = full_index[i0], full_index[i1]
            add_flag(sid, "rain_mm", t0, t1, "impossible rain amount", "exclude",
                     f"{x.iloc[sl].sum():.1f} mm in {i1 - i0 + 1} readings with humidity {rhv.iloc[sl].mean():.0f}% and sunlight {work[sid]['ghi_wm2'].iloc[sl].mean():.0f} W/m2, "
                     f"while nearby stations recorded at most {pmax.iloc[sl].max():.1f} mm; false tips, not rain{log_ref(sid, t0, 2, "rain_mm")}.")
            work[sid].iloc[i0:i1 + 1, work[sid].columns.get_loc("rain_mm")] = np.nan

        # sunlight sensor covered (GH_E05)
        Gd = panel["ghi_wm2"].resample("D").sum(min_count=100)
        peers = peers_of(sid, "ghi_wm2", stations, pos)
        rr = (Gd[sid] / Gd[peers].median(axis=1)).dropna()
        if len(rr) >= 7:
            norm = rr / rr.median()
            low = (norm < CFG["ghi_cover_ratio"]).to_numpy()
            for i0, i1 in runs(low):
                t0 = norm.index[i0]; t1 = norm.index[i1] + pd.Timedelta("1D") - STEP
                add_flag(sid, "ghi_wm2", t0, t1, "sunlight sensor covered", "exclude",
                         f"Daily sunlight was {norm.iloc[i0:i1 + 1].mean():.0%} of this station's usual share of the neighbours' total, so the sensor was likely covered by snow or dirt{log_ref(sid, t0, 3, "ghi_wm2")}.",
                         conf="medium")

    write_flags()


# --------------------------------------------------------------------------
# 8. OUTPUT: merge overlaps, collapse logger-wide failures, write flags.csv
# --------------------------------------------------------------------------
def write_flags():
    df = pd.DataFrame(FLAGS)
    if df.empty:
        df = pd.DataFrame(columns=["station_id", "channel", "start", "end", "issue", "action", "note"])
    # merge overlapping rows with the same station, channel and action
    rows = []
    for (sid, ch, act), g in df.sort_values("start").groupby(["station_id", "channel", "action"], sort=False):
        cur = None
        for r in g.itertuples(index=False):
            if cur is not None and r.start <= cur["end"] + pd.Timedelta("10min") and r.issue == cur["issue"]:
                cur["end"] = max(cur["end"], r.end)
            elif cur is not None and r.start <= cur["end"] and act == "exclude":
                cur["end"] = max(cur["end"], r.end)
                if r.issue not in cur["issue"]:
                    cur["issue"] += " + " + r.issue
                    cur["note"] = cur["note"].rstrip(".") + "; also " + r.note[0].lower() + r.note[1:]
            else:
                if cur is not None:
                    rows.append(cur)
                cur = r._asdict()
        rows.append(cur)
    df = pd.DataFrame(rows, columns=["station_id", "channel", "start", "end", "issue", "action", "note"]) if rows and rows[0] else pd.DataFrame(columns=["station_id", "channel", "start", "end", "issue", "action", "note"])
    # collapse >= N channels excluded over the same window into one 'all' row (XC_E03)
    out = []
    for sid, g in df.groupby("station_id"):
        ex = g[(g["action"] == "exclude") & (g["channel"].isin(CHANNELS))]
        used = set()
        for i, r in ex.iterrows():
            if i in used:
                continue
            same = ex[(ex["start"] - r["start"]).abs().le(pd.Timedelta("1h")) & (ex["end"] - r["end"]).abs().le(pd.Timedelta("1h"))]
            if same["channel"].nunique() >= CFG["collapse_min_channels"]:
                used |= set(same.index)
                out.append(dict(station_id=sid, channel="all", start=same["start"].min(), end=same["end"].max(),
                                issue="several sensors failed together", action="exclude",
                                note=f"{same['channel'].nunique()} channels ({', '.join(sorted(same['channel'].unique()))}) failed over the same period, which points to a logger or power fault.{''}"))
        out.extend(g.drop(index=list(used)).to_dict("records"))
    df = pd.DataFrame(out, columns=["station_id", "channel", "start", "end", "issue", "action", "note"]).sort_values(["station_id", "start", "channel"])
    df["start_utc"] = df["start"].map(fmt)
    df["end_utc"] = df["end"].map(fmt)
    df["note"] = df["note"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]]
    df.to_csv("flags.csv", index=False)
    print(f"wrote flags.csv with {len(df)} rows "
          f"({(df['action'] == 'exclude').sum()} exclude, {(df['action'] == 'correct').sum()} correct, {(df['action'] == 'keep').sum()} keep)")


if __name__ == "__main__":
    main()
