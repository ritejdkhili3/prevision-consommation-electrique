# ⚡ Prévision de la consommation électrique française (J+1)

Prévoir, chaque soir, la consommation électrique horaire de la France pour le lendemain. C'est la donnée qui permet au gestionnaire du réseau d'équilibrer production et consommation.

Le modèle est comparé à la **prévision officielle publiée par le gestionnaire du réseau** (ENTSO-E), sur deux années jamais vues pendant l'entraînement, dont **2020 avec le premier confinement**.

**Stack :** Python · pandas · LightGBM · statsforecast (MSTL) · conformal prediction · Open-Meteo · GitHub Actions

![Une semaine de prévisions](reports/semaine_janvier_2019.png)

## Données réelles

| Source | Contenu |
|---|---|
| [Open Power System Data](https://data.open-power-system-data.org/time_series/) | Consommation horaire de la France 2015-2020 et prévision J-1 du gestionnaire (ENTSO-E) |
| [Open-Meteo](https://open-meteo.com/) (archive ERA5) | Température horaire de 8 grandes villes, pondérée par la population |

Nettoyage : 50 392 heures, 43 heures manquantes et 1 valeur impossible (158 GW) retirées puis interpolées.

## Méthode

- **Prévision J+1 sans fuite d'information** : le jour D est prévu à la fin du jour D-1. Les retards de consommation sont donc d'au moins 24 h, et un test vérifie qu'aucune variable ne « voit » le jour prévu.
- **Variables** : calendrier (heure, jour, saison), jours fériés, ponts, fêtes de fin d'année, mois d'août, température, degrés de chauffage et de climatisation, inertie thermique, consommation 1, 2, 3, 7 et 14 jours avant.
- **4 méthodes comparées** :

| Méthode | Principe |
|---|---|
| Naïf semaine | Même heure, 7 jours plus tôt |
| MSTL | Décomposition multi-saisonnière (jour et semaine) + tendance ETS, réestimée jour par jour |
| **LightGBM** | Gradient boosting sur toutes les variables |
| Gestionnaire du réseau | Prévision officielle J-1, la référence à battre |

- **Intervalles de prédiction à 90 %** par *conformal prediction*. Les erreurs sont mesurées heure par heure sur l'année précédant le test, et la couverture est garantie sans hypothèse sur la forme des erreurs.

## Résultats

| | 2019 MAPE | 2019 RMSE | 2020 MAPE | 2020 RMSE |
|---|---|---|---|---|
| Naïf semaine | 6,12 % | 4 646 MW | 5,53 % | 4 097 MW |
| MSTL | 2,70 % | 2 184 MW | 2,67 % | 1 911 MW |
| **LightGBM** | **1,73 %** | 1 236 MW | 2,46 % | 1 794 MW |
| Gestionnaire du réseau | 1,74 % | 1 181 MW | 1,95 % | 1 303 MW |

![Comparaison](reports/comparaison_mape.png)

- **2019** : l'erreur moyenne du modèle (1,73 %) est au niveau de la prévision officielle (1,74 %), et l'intervalle à 90 % contient la valeur réelle **90,0 %** du temps.
- **2020** : le confinement du 17 mars fait chuter la consommation d'une façon jamais vue dans l'historique. L'erreur du modèle monte jusqu'à 14 % le 23 mars, et la couverture de l'intervalle tombe à 84 %. Le gestionnaire, qui intègre de l'expertise humaine, s'adapte plus vite. C'est la limite d'un modèle appris sur le passé face à une rupture.
- **Ce qui compte le plus** : la consommation de la veille (69 % du gain des arbres), celle de la semaine précédente, le jour de la semaine et la température lissée sur 24 h.

![Erreur 2020](reports/erreur_2020_covid.png)

> **Honnêteté sur la comparaison** : le modèle utilise la température *observée*, alors qu'en conditions réelles on dispose seulement de la température *prévue* pour le lendemain (erreur typique d'environ 1 °C). L'écart avec le gestionnaire est donc légèrement flatteur pour le modèle.

## Utilisation

```bash
pip install -r requirements.txt
python -m src.prepare     # télécharge et nettoie les données (≈ 130 Mo)
python -m src.backtest    # compare les 4 méthodes sur 2019 et 2020 → reports/metrics.json
python -m src.figures     # graphiques → reports/*.png
pytest -q                 # absence de fuite d'information, jours fériés, nettoyage
```

La CI rejoue toute la chaîne (téléchargement, backtest, graphiques) et publie les résultats dans `reports/`.

## Pistes

- Remplacer la température observée par des prévisions météo archivées.
- Ajouter une variable « régime exceptionnel » (confinement, grève) et réentraîner en ligne pour s'adapter plus vite aux ruptures.
- Prévoir directement les quantiles (régression quantile) et comparer avec l'approche conforme.
