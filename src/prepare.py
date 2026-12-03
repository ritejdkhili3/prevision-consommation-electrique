"""Construit le jeu de données : consommation électrique horaire de la France + température.

Sources (ouvertes) :
- Open Power System Data : consommation réalisée et prévision J-1 publiée par le gestionnaire du réseau (ENTSO-E)
- Open-Meteo (archive ERA5) : température horaire de 8 grandes villes, pondérée par la population
Usage : python -m src.prepare
"""
import io
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OPSD = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
# (latitude, longitude, population de l'aire urbaine en millions) : la température « France » est une moyenne pondérée.
VILLES = {"Paris": (48.85, 2.35, 13.0), "Lyon": (45.76, 4.84, 2.3), "Marseille": (43.30, 5.37, 1.9),
          "Toulouse": (43.60, 1.44, 1.4), "Lille": (50.63, 3.06, 1.5), "Bordeaux": (44.84, -0.58, 1.4),
          "Nantes": (47.22, -1.55, 1.0), "Strasbourg": (48.57, 7.75, 0.8)}


def charger_consommation(cache: Path) -> pd.DataFrame:
    if not cache.exists():
        cache.write_bytes(requests.get(OPSD, timeout=300).content)
    df = pd.read_csv(cache, usecols=["utc_timestamp", "FR_load_actual_entsoe_transparency",
                                     "FR_load_forecast_entsoe_transparency"], parse_dates=["utc_timestamp"])
    df.columns = ["ts", "conso_mw", "prevision_gestionnaire_mw"]
    return df.set_index("ts")


def charger_temperature(debut: str, fin: str) -> pd.Series:
    series, poids = [], []
    for nom, (lat, lon, pop) in VILLES.items():
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
            "latitude": lat, "longitude": lon, "start_date": debut, "end_date": fin,
            "hourly": "temperature_2m", "timezone": "UTC"})
        h = r.json()["hourly"]
        series.append(pd.Series(h["temperature_2m"], index=pd.to_datetime(h["time"], utc=True), name=nom))
        poids.append(pop)
    t = pd.concat(series, axis=1)
    return (t * pd.Series(poids, index=t.columns)).sum(axis=1) / sum(poids)


def nettoyer(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Grille horaire complète, valeurs aberrantes retirées puis interpolées (au plus 6 h d'affilée)."""
    df = df.loc["2015-01-01":"2020-09-30"].asfreq("h")
    manquants = int(df["conso_mw"].isna().sum())
    # Une consommation hors de [20 GW, 110 GW] est physiquement impossible pour la France (record : ~102 GW en 2012).
    aberrants = int(((df["conso_mw"] < 20_000) | (df["conso_mw"] > 110_000)).sum())
    df.loc[(df["conso_mw"] < 20_000) | (df["conso_mw"] > 110_000), "conso_mw"] = None
    df["conso_mw"] = df["conso_mw"].interpolate(limit=6)
    return df.dropna(subset=["conso_mw"]), {"heures_manquantes": manquants, "valeurs_aberrantes": aberrants}


def main() -> None:
    DATA.mkdir(exist_ok=True)
    df, qualite = nettoyer(charger_consommation(DATA / "opsd_brut.csv"))
    df["temperature"] = charger_temperature("2015-01-01", "2020-09-30").reindex(df.index).interpolate(limit=3)
    df.to_parquet(DATA / "france_horaire.parquet")
    print(f"{len(df)} heures, {df.index.min()} → {df.index.max()}", qualite)


if __name__ == "__main__":
    main()
