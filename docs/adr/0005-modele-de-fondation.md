# ADR 0005 : un modèle de fondation comme adversaire, pas comme remplaçant

## Contexte
Les modèles de séries temporelles pré-entraînés prévoient une série jamais vue, sans entraînement. Il faut savoir s'ils rendent le LightGBM inutile.

## Options
- **Ne pas tester** : la question se poserait à chaque lecture du projet.
- **Affiner un modèle sur les 60 hôtels** : coûteux sur CPU, et la comparaison ne dirait plus ce que vaut le modèle tel quel.
- **Chronos-Bolt sans entraînement**, sur les mêmes origines, les mêmes hôtels et les mêmes horizons que le backtest.

## Décision
La troisième option, avec `chronos-bolt-small` et deux ans d'historique par hôtel. La baseline naïve est recalculée dans le même passage : elle retombe sur les valeurs du backtest principal, ce qui prouve que les deux mesures portent sur les mêmes données.

| WAPE | J+7 | J+30 | J+90 |
|---|---:|---:|---:|
| LightGBM global | 4,6 % | 9,1 % | 11,6 % |
| Chronos-Bolt, sans entraînement | 10,7 % | 12,1 % | 12,6 % |
| Naïve Y-1 | 14,4 % | 15,3 % | 15,5 % |

## Conséquences
- LightGBM reste en production. Son avance à J+7 vient du portefeuille déjà réservé, que Chronos ne voit pas.
- À J+90, le portefeuille est presque vide et l'écart tombe à un point. Pour un hôtel qui ouvre, ou sans historique de réservations, Chronos serait un point de départ raisonnable.
- Son intervalle à 80 % ne couvre que 71,3 % des nuits, contre 76,4 % pour LightGBM. Il sous-estime aussi la demande d'environ 2 %.
- PyTorch reste dans un extra (`--extra deep`) : le projet s'installe toujours sans lui.
