"""Compare plusieurs méthodes de prévision J+1 sur deux années de test jamais vues à l'entraînement.

- 2019 : année « normale »      → modèles entraînés sur 2015-2018
- 2020 : jan.-sept., avec le confinement Covid → modèles entraînés sur 2015-2019

Méthodes :
  naïf semaine        la consommation de la même heure, 7 jours plus tôt
  MSTL                décomposition multi-saisonnière (jour, semaine) + tendance, statsforecast
  LightGBM            gradient boosting sur calendrier, jours fériés, température et retards
  gestionnaire réseau prévision J-1 officielle publiée sur ENTSO-E (la référence à battre)

Intervalles de prédiction : conformal prediction par heure de la journée (garantie de couverture
sans hypothèse sur la loi des erreurs), calibrés sur l'année précédant le test.
Usage : python -m src.backtest
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoETS

from src.features import construire

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PARAMS = dict(n_estimators=900, learning_rate=0.03, num_leaves=63, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)
NIVEAU = 0.90


def mape(y, p):
    return float(np.mean(np.abs((y - p) / y)) * 100)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def lightgbm(X, y, debut_train, fin_train):
    m = (X.index >= debut_train) & (X.index < fin_train) & X.notna().all(axis=1)
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(X[m], y[m])
    return model


def mstl_jour_par_jour(y: pd.Series, debut_test: str, fin_test: str) -> pd.Series:
    """Prévision J+1 glissante : chaque jour, le modèle reçoit l'historique jusqu'à la veille."""
    df = pd.DataFrame({"unique_id": "FR", "ds": y.index.tz_localize(None), "y": y.values})
    test = df[(df.ds >= debut_test) & (df.ds < fin_test)]
    histo = df[df.ds < debut_test].tail(24 * 7 * 8)  # 8 semaines suffisent pour les saisonnalités jour/semaine
    sf = StatsForecast(models=[MSTL(season_length=[24, 168], trend_forecaster=AutoETS(model="ZZN"))], freq="h")
    cv = sf.cross_validation(df=pd.concat([histo, test]), h=24, step_size=24, n_windows=len(test) // 24,
                             refit=False)
    return pd.Series(cv["MSTL"].values, index=pd.to_datetime(cv["ds"]).dt.tz_localize("UTC"))


def evaluer(df, X, annee_test: int) -> dict:
    debut, fin = f"{annee_test}-01-01", f"{annee_test + 1}-01-01"
    y = df["conso_mw"]
    t = (y.index >= debut) & (y.index < fin) & X.notna().all(axis=1)
    yt = y[t]

    # Calibration conforme : modèle entraîné jusqu'à l'année N-2, résidus mesurés sur l'année N-1.
    cal_debut = f"{annee_test - 1}-01-01"
    m_cal = lightgbm(X, y, "2015-01-01", cal_debut)
    c = (y.index >= cal_debut) & (y.index < debut) & X.notna().all(axis=1)
    residus = pd.DataFrame({"h": X.loc[c, "heure"], "e": np.abs(y[c] - m_cal.predict(X[c]))})
    q = residus.groupby("h")["e"].quantile(NIVEAU)

    t0 = time.perf_counter()
    model = lightgbm(X, y, "2015-01-01", debut)
    duree_lgb = time.perf_counter() - t0
    p_lgb = pd.Series(model.predict(X[t]), index=yt.index)
    marge = X.loc[t, "heure"].map(q).values
    couverture = float(np.mean((yt >= p_lgb - marge) & (yt <= p_lgb + marge)))

    p_naif = y.shift(168)[t]
    p_mstl = mstl_jour_par_jour(y, debut, fin).reindex(yt.index)
    p_gest = df.loc[t, "prevision_gestionnaire_mw"]

    res = {}
    for nom, p in [("naïf semaine", p_naif), ("MSTL", p_mstl), ("LightGBM", p_lgb), ("gestionnaire réseau", p_gest)]:
        ok = p.notna()
        res[nom] = {"MAPE_%": round(mape(yt[ok], p[ok]), 2), "RMSE_MW": round(rmse(yt[ok], p[ok]))}
    res["LightGBM"]["couverture_intervalle_90%"] = round(couverture, 3)
    res["LightGBM"]["largeur_moyenne_intervalle_MW"] = round(float(2 * marge.mean()))
    res["LightGBM"]["entrainement_s"] = round(duree_lgb, 1)

    erreur_jour = (np.abs(yt - p_lgb) / yt).resample("D").mean() * 100
    pires = erreur_jour.sort_values(ascending=False).head(5)
    res["pires_jours_LightGBM"] = {d.strftime("%Y-%m-%d"): round(v, 1) for d, v in pires.items()}
    importance = pd.Series(model.booster_.feature_importance("gain"), index=X.columns)
    res["variables_principales"] = (importance / importance.sum()).sort_values(ascending=False).head(8).round(3).to_dict()
    pd.DataFrame({"reel": yt, "lightgbm": p_lgb, "bas": p_lgb - marge, "haut": p_lgb + marge,
                  "gestionnaire": p_gest, "mstl": p_mstl}).to_parquet(REPORTS / f"predictions_{annee_test}.parquet")
    return res


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    df = pd.read_parquet(ROOT / "data" / "france_horaire.parquet")
    X = construire(df)
    resultats = {str(a): evaluer(df, X, a) for a in (2019, 2020)}
    (REPORTS / "metrics.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
