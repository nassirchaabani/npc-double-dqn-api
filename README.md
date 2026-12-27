# NPC RL MLOps

[![Tests](https://github.com/nassirchaabani/npc-double-dqn-api/actions/workflows/ci.yml/badge.svg)](https://github.com/nassirchaabani/npc-double-dqn-api/actions/workflows/ci.yml)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Projet personnel autour du comportement d'un NPC dans un petit GridWorld. Un Double DQN apprend à atteindre une cible en évitant un obstacle. L'état utilise les positions relatives de la cible et de l'obstacle afin de mieux généraliser aux placements aléatoires. Le modèle entraîné peut ensuite être évalué et exposé par une API FastAPI.

## Prérequis

- Windows, Linux ou macOS
- Python 3.10 (le projet est volontairement fixé sur cette version)

## Installation sous Windows

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Il n'est pas nécessaire d'activer l'environnement virtuel. Cette méthode évite aussi les restrictions PowerShell liées à `Activate.ps1`.

## Utilisation

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.train --episodes 2000
.\.venv\Scripts\python.exe -m src.evaluate --episodes 500
.\.venv\Scripts\python.exe -m uvicorn src.api:app --reload
```

L'entraînement crée `artifacts/npc_dqn.pt`. Un modèle issu de l'ancienne représentation d'état ne doit pas être réutilisé avec cette version. Tant que le nouveau fichier n'existe pas, `/predict` répond volontairement avec le statut 503 au lieu de simuler une prédiction.

Endpoints : `/health`, `/predict`, `/metrics`. Les modèles entraînés ne sont pas inclus dans ce dépôt : il faut lancer l'entraînement pour les obtenir.

## Résultats mesurés

Au départ, je comparais le DQN et le Double DQN avec une seule graine : 94,8 % contre 95,4 % de réussite. Un écart de 0,6 point sur un seul entraînement ne prouve rien, alors j'ai refait la mesure avec 10 graines. Chaque modèle est entraîné pendant 2 000 épisodes, puis évalué sur les mêmes 500 épisodes (graines 10 000 à 10 499), jamais vus à l'entraînement.

| Politique | Réussite | Min - max | Collisions | Temps écoulé |
| --- | ---: | ---: | ---: | ---: |
| Aléatoire | 40,4 % | | 43,6 % | 16,0 % |
| DQN classique | 95,0 % ± 1,6 | 92,6 - 97,8 % | 3,4 % | 1,6 % |
| Double DQN | 94,8 % ± 1,9 | 90,8 - 96,8 % | 2,7 % | 2,5 % |
| Plus court chemin | 100 % | | 0 % | 0 % |

Le ± est l'écart type entre les 10 entraînements.

- **L'avantage du Double DQN disparaît.** L'écart moyen est de -0,3 point, avec un écart type de 2,2 points d'une graine à l'autre. Sur cette petite grille, je ne peux pas départager les deux algorithmes.
- **Les agents ne sont pas parfaits.** Un parcours en largeur réussit à chaque fois, donc les 5 % d'échecs viennent bien des modèles et pas d'une grille impossible.
- **Il y a deux types d'échecs :** l'agent touche l'obstacle, ou il n'atteint pas la cible en 50 pas.

Le détail par graine est dans `artifacts/multi_seed_results.json`. Pour refaire la mesure (20 entraînements, une dizaine de minutes ou plus selon la machine) :

~~~powershell
.\.venv\Scripts\python.exe -m src.multi_seed --jobs 2
~~~

La comparaison sur une seule graine reste disponible :

~~~powershell
.\.venv\Scripts\python.exe -m src.train --episodes 2000 --algorithm dqn --output artifacts/npc_classic_dqn.pt
.\.venv\Scripts\python.exe -m src.compare_baselines --episodes 500
~~~
