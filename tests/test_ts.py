import numpy as np
import pandas as pd

from src.features import construire
from src.prepare import nettoyer


def serie(n_jours=30, seed=0):
    idx = pd.date_range("2019-01-01", periods=24 * n_jours, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    conso = 55_000 + 8_000 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 500, len(idx))
    return pd.DataFrame({"conso_mw": conso, "prevision_gestionnaire_mw": conso, "temperature": 8.0}, index=idx)


def test_aucune_fuite_d_information():
    """Modifier la consommation du jour D ne doit changer aucune variable utilisée pour prévoir le jour D."""
    df = serie()
    X1 = construire(df)
    jour = slice("2019-01-20", "2019-01-20")
    df2 = df.copy()
    df2.loc[jour, "conso_mw"] += 10_000
    X2 = construire(df2)
    pd.testing.assert_frame_equal(X1.loc[jour], X2.loc[jour])


def test_jours_feries_et_ponts():
    X = construire(serie(n_jours=160))
    assert X.loc["2019-05-01 12:00", "ferie"].item() == 1  # 1er mai
    assert X.loc["2019-05-31 12:00", "pont"].item() == 1  # vendredi après l'Ascension (30 mai)
    assert X.loc["2019-05-02 12:00", "ferie"].item() == 0


def test_nettoyage_valeurs_aberrantes():
    df = serie()
    df.index = df.index - (df.index[0] - pd.Timestamp("2015-01-01", tz="UTC"))
    df.iloc[100, 0] = 158_000  # valeur impossible
    df = df.drop(df.index[200:203])  # 3 heures manquantes
    propre, qualite = nettoyer(df)
    assert qualite == {"heures_manquantes": 3, "valeurs_aberrantes": 1}
    assert propre["conso_mw"].max() < 110_000 and len(propre) == 24 * 30
