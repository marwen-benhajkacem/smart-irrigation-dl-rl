"""Transforme ERA5-Land en séries JOURNALIÈRES (comme gym-DSSAT) -> data/processed/era5_daily.csv
Entrées :
  data/raw/era5land_point/*.csv : séries HORAIRES t2m (K), tp (m), ssrd (J/m2), DÉJÀ dé-cumulées
      (jeu reanalysis-era5-land-timeseries ; la valeur datée t couvre l'heure (t-1h, t]).
  data/raw/era5_sw/*.zip : moyennes JOURNALIÈRES swvl1-3 en UTC (jeu derived-era5-land-daily-statistics),
      téléchargées par scripts/03_download_era5_soil.py.
Sorties : rain (mm), tmax/tmin (°C), srad (MJ/m2/j), sw_top (couche 1), sw_root (moyenne pondérée 0-100 cm), saisonnalité.
Usage : python -m src.era5_prepare
"""
import glob
import zipfile

import netCDF4
import numpy as np
import pandas as pd

from . import config as C


def load_hourly():
    files = sorted(glob.glob(str(C.DATA_RAW / "era5land_point" / "*.csv")))
    if not files:
        raise FileNotFoundError("Aucun CSV horaire ERA5 : lancez python -m src.era5_download")
    parts = []
    for f in files:
        d = pd.read_csv(f, parse_dates=["valid_time"]).set_index("valid_time")
        parts.append(d.drop(columns=[c for c in ("latitude", "longitude") if c in d.columns]))
    h = pd.concat(parts, axis=1).sort_index()
    h = h.loc[:, ~h.columns.duplicated()]
    for c in ("t2m", "tp", "ssrd"):
        if c not in h.columns:
            raise KeyError(f"colonne {c} absente des CSV horaires : {list(h.columns)}")
    print("Horaire :", list(h.columns), "|", len(h), "heures", f"({h.index.min()} -> {h.index.max()})")
    return h


def daily_weather(h):
    temp = h["t2m"] - 273.15 if h["t2m"].mean() > 100 else h["t2m"]   # K -> °C
    rain_h = h["tp"].clip(lower=0) * 1000.0      # déjà horaire : m -> mm (négatifs = bruit numérique)
    srad_h = h["ssrd"].clip(lower=0) / 1e6       # déjà horaire : J/m2 -> MJ/m2
    day_acc = (h.index - pd.Timedelta(hours=1)).normalize()   # cumul daté t = heure (t-1h, t]
    day_ins = h.index.normalize()
    met = pd.DataFrame({
        "tmax": temp.groupby(day_ins).max(),
        "tmin": temp.groupby(day_ins).min(),
        "rain": rain_h.groupby(day_acc).sum(),
        "srad": srad_h.groupby(day_acc).sum(),
    })
    full = (rain_h.groupby(day_acc).size().reindex(met.index) == 24) & \
           (temp.groupby(day_ins).size().reindex(met.index) == 24)
    return met[full]


def load_soil():
    zips = sorted(glob.glob(str(C.DATA_RAW / "era5_sw" / "*.zip")))
    if not zips:
        raise FileNotFoundError("Aucun fichier d'humidité : lancez scripts/03_download_era5_soil.py")
    series = {"swvl1": [], "swvl2": [], "swvl3": []}
    point = None
    for zf in zips:
        with zipfile.ZipFile(zf) as z:
            for name in z.namelist():
                ds = netCDF4.Dataset("mem.nc", memory=z.read(name))
                var = next((v for v in series if v in ds.variables), None)
                if var is not None:
                    lat, lon = ds.variables["latitude"][:], ds.variables["longitude"][:]
                    i, j = int(np.abs(lat - C.ERA5_LAT).argmin()), int(np.abs(lon - C.ERA5_LON).argmin())
                    point = (round(float(lat[i]), 2), round(float(lon[j]), 2))
                    t = ds.variables["valid_time"]
                    dates = netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False,
                                             only_use_python_datetimes=True)
                    vals = np.ma.filled(ds.variables[var][:, i, j].astype(float), np.nan)
                    series[var].append(pd.Series(vals, index=pd.to_datetime([d.date() for d in dates])))
                ds.close()
    missing = [v for v, l in series.items() if not l]
    if missing:
        raise KeyError(f"variables d'humidité absentes : {missing}")
    s = pd.DataFrame({v: pd.concat(l).sort_index() for v, l in series.items()})
    s = s[~s.index.duplicated()]
    print("Humidité du sol :", len(s), "jours", f"({s.index.min().date()} -> {s.index.max().date()})",
          "| point retenu", point)
    return s


def main():
    h = load_hourly()
    met = daily_weather(h)
    yr = met["rain"].groupby(met.index.year)
    full_years = yr.size() >= 365
    jja = met[met.index.month.isin([6, 7, 8])]
    print(f"Météo : {len(met)} jours complets | pluie annuelle moyenne {yr.sum()[full_years].mean():.0f} mm "
          f"(min {yr.sum()[full_years].min():.0f}, max {yr.sum()[full_years].max():.0f}) "
          f"| Tmax moyenne juin-août {jja['tmax'].mean():.1f} °C")

    if all(c in h.columns for c in ("swvl1", "swvl2", "swvl3")):
        soil = h[["swvl1", "swvl2", "swvl3"]].groupby(h.index.normalize()).mean()
        print("Humidité du sol : moyenne journalière des valeurs horaires,", len(soil), "jours")
    else:
        soil = load_soil()
    daily = met.join(soil, how="inner")
    daily["sw_top"] = daily["swvl1"]
    daily["sw_root"] = (daily["swvl1"] * 7 + daily["swvl2"] * 21 + daily["swvl3"] * 72) / 100
    daily = daily[["tmax", "tmin", "rain", "srad", "sw_top", "sw_root"]].dropna()
    daily.index.name = "date"
    doy = daily.index.dayofyear.values
    daily["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    daily["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out = C.DATA_PROC / "era5_daily.csv"
    daily.reset_index().to_csv(out, index=False)
    print(daily.describe().round(3))
    print(f"{len(daily)} jours ({daily.index.min().date()} -> {daily.index.max().date()}) -> {out}")


if __name__ == "__main__":
    main()
