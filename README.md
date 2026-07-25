# Classification du risque de diabète

Pipeline de classification supervisée pour prédire le risque de diabète à partir d'indicateurs cliniques, avec un accent mis sur la rigueur méthodologique plutôt que sur la seule performance du modèle.

## Contexte

Ce projet illustre une démarche complète de data science appliquée à la santé : de l'exploration des données brutes jusqu'à l'interprétation des résultats, en passant par la détection et la correction d'un piège méthodologique courant (la fuite de données lors de l'imputation).

## Dataset

**Pima Indians Diabetes Database** — collecté à l'origine par le *National Institute of Diabetes and Digestive and Kidney Diseases* (NIDDK), disponible publiquement sur Kaggle.

- 768 observations, 8 variables cliniques (Glucose, IMC, âge, pression artérielle, etc.)
- Variable cible binaire : `Outcome` (0 = non-diabétique, 1 = diabétique)
- Déséquilibre modéré : 65% / 35%

## Démarche

1. **Exploration des données** — statistiques descriptives, détection de valeurs aberrantes
2. **Nettoyage** — identification des zéros physiologiquement impossibles (ex: IMC = 0) traités comme valeurs manquantes
3. **Split train/test avant imputation** — pour éviter toute fuite de données (voir *Point méthodologique* ci-dessous)
4. **Modélisation** — comparaison régression logistique (baseline interprétable) vs Random Forest
5. **Évaluation** — accuracy, precision, recall, F1, ROC-AUC (l'accuracy seule étant trompeuse sur un dataset déséquilibré)
6. **Interprétabilité** — feature importance et coefficients standardisés

## Point méthodologique clé

Une première version de ce pipeline imputait les valeurs manquantes en les regroupant par la variable cible (`Outcome`) — une fuite de données qui gonflait artificiellement les résultats (jusqu'à 87% d'accuracy et 0.94 de ROC-AUC pour la Random Forest, avec l'Insuline comme variable la plus "importante", ce qui n'avait pas de sens clinique).

Après correction — imputation calculée uniquement sur le train puis appliquée au test — les résultats sont plus modestes mais fiables, et la variable la plus prédictive redevient le Glucose, cohérent avec la littérature médicale sur le diabète de type 2.

## Résultats

| Modèle | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Régression logistique | 0.708 | 0.600 | 0.500 | 0.545 | 0.813 |
| Random Forest | 0.740 | 0.606 | 0.741 | 0.667 | 0.825 |

Le Random Forest est retenu pour son meilleur recall — critique dans un contexte médical où rater un cas positif est plus coûteux qu'une fausse alerte.

**Variables les plus prédictives** : Glucose, IMC, Âge.

## Limites

- Dataset relativement petit (768 lignes)
- Taux élevé de valeurs manquantes sur `Insulin` (49%) et `SkinThickness` (30%)
- Un usage clinique réel nécessiterait un dataset plus large et une validation médicale

## Structure du repo

```
├── diabetes_classification.ipynb   # Notebook complet avec analyses et visualisations
├── diabetes_named.csv              # Dataset avec noms de colonnes
└── README.md
```

## Lancer le projet

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook diabetes_classification.ipynb
```

## Stack technique

Python · pandas · scikit-learn · matplotlib · seaborn
