"""Variables explicatives pour une prévision « J+1 » : le jour D est prévu à la fin du jour D-1.

Règle d'or : aucune variable ne doit utiliser une information inconnue au moment de la prévision.
Les retards de consommation sont donc d'au moins 24 h, et les moyennes glissantes s'arrêtent à la veille.
"""
import holidays
import numpy as np
import pandas as pd

FERIES = holidays.France(years=range(2014, 2022))


def construire(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    local = df.index.tz_convert("Europe/Paris")
    X["heure"] = local.hour
    X["jour_semaine"] = local.dayofweek
    X["mois"] = local.month
    X["jour_annee_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    X["jour_annee_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    jours = pd.DatetimeIndex(local.normalize().tz_localize(None))
    feries = pd.DatetimeIndex(sorted(FERIES.keys()))
    X["ferie"] = jours.isin(feries).astype(int)
    X["veille_ferie"] = (jours + pd.Timedelta(days=1)).isin(feries).astype(int)
    X["lendemain_ferie"] = (jours - pd.Timedelta(days=1)).isin(feries).astype(int)
    # Pont : un lundi ou un vendredi coincé entre un férié et le week-end.
    X["pont"] = (((X["jour_semaine"] == 0) & (X["lendemain_ferie"] == 0) & (X["veille_ferie"] == 1)) |
                 ((X["jour_semaine"] == 4) & (X["lendemain_ferie"] == 1))).astype(int)
    X["vacances_noel"] = ((local.month == 12) & (local.day >= 24) | (local.month == 1) & (local.day <= 2)).astype(int)
    X["aout"] = (local.month == 8).astype(int)

    # Météo : la France chauffe beaucoup à l'électricité, la température est le premier facteur.
    t = df["temperature"]
    X["temperature"] = t
    X["degres_chauffage"] = (15 - t).clip(lower=0)
    X["degres_clim"] = (t - 22).clip(lower=0)
    X["temperature_lissee_24h"] = t.rolling(24, min_periods=1).mean()  # inertie thermique des bâtiments

    y = df["conso_mw"]
    for h in (24, 48, 72, 168, 336):
        X[f"conso_retard_{h}h"] = y.shift(h)
    veille = y.shift(24).rolling(24).mean()
    X["conso_moyenne_veille"] = veille
    X["conso_meme_heure_moy_semaine"] = sum(y.shift(24 * k) for k in range(1, 8)) / 7
    return X
