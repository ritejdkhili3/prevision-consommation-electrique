"""Figures du rapport (générées par la CI). Usage : python -m src.figures"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "reports"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def main() -> None:
    p19 = pd.read_parquet(R / "predictions_2019.parquet")
    p20 = pd.read_parquet(R / "predictions_2020.parquet")
    m = json.loads((R / "metrics.json").read_text(encoding="utf-8"))

    semaine = p19.loc["2019-01-21":"2019-01-28"] / 1000
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(semaine.index, semaine["bas"], semaine["haut"], color="#8b7bff", alpha=0.2, label="intervalle 90 %")
    ax.plot(semaine.index, semaine["reel"], color="#111", lw=1.6, label="consommation réelle")
    ax.plot(semaine.index, semaine["lightgbm"], color="#6a4cff", lw=1.3, label="prévision LightGBM")
    ax.plot(semaine.index, semaine["gestionnaire"], color="#2bb594", lw=1, ls="--", label="prévision du gestionnaire")
    ax.set_ylabel("GW"); ax.set_title("Une semaine de janvier 2019 : prévision J+1")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout(); fig.savefig(R / "semaine_janvier_2019.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, annee in zip(axes, ("2019", "2020")):
        noms = list(m[annee])[:4]
        vals = [m[annee][n]["MAPE_%"] for n in noms]
        ax.barh(noms, vals, color=["#c9cfdb", "#a99cff", "#6a4cff", "#2bb594"])
        for i, v in enumerate(vals):
            ax.text(v + 0.05, i, f"{v:.2f} %", va="center", fontsize=9)
        ax.set_title(f"Erreur moyenne (MAPE) en {annee}"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(R / "comparaison_mape.png"); plt.close(fig)

    err = (abs(p20["reel"] - p20["lightgbm"]) / p20["reel"]).resample("D").mean() * 100
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(err.index, err.values, color="#6a4cff", lw=1)
    ax.axvspan(pd.Timestamp("2020-03-17", tz="UTC"), pd.Timestamp("2020-05-11", tz="UTC"), color="#ff6b6b", alpha=0.15,
               label="1er confinement")
    ax.set_ylabel("erreur journalière (%)"); ax.set_title("2020 : le confinement fait sortir le modèle de son domaine connu")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(R / "erreur_2020_covid.png"); plt.close(fig)


if __name__ == "__main__":
    main()
