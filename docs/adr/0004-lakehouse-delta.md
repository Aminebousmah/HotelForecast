# ADR 0004 : un lakehouse Delta calculé par PySpark

## Contexte
Le générateur écrit 4,3 millions de demandes de réservation. Le modèle a besoin de l'historique du portefeuille : combien de chambres étaient déjà réservées à chaque nombre de jours avant l'arrivée. Jusqu'ici, ces tableaux venaient directement de la mémoire du simulateur, ce qu'aucun hôtel réel ne peut faire.

## Options
- **Tout calculer dans ClickHouse** : rapide, mais l'historique brut reste lié à un serveur, et une correction tardive oblige à réécrire des partitions à la main.
- **Fichiers Parquet simples** : ouverts, mais sans transaction. Un traitement interrompu laisse une table à moitié écrite.
- **Delta Lake avec PySpark** : fichiers ouverts, écritures atomiques, `MERGE`, et le même code sur un PC et sur Databricks.

## Décision
Trois couches Delta. *Bronze* garde chaque lot tel qu'il est reçu. *Silver* applique les règles de qualité, met les lignes refusées en quarantaine avec leur motif, puis fusionne sur l'identifiant de réservation. *Gold* reconstruit les chiffres par nuit et la courbe de réservation.

La courbe est une fonction en escalier : une ligne par changement du nombre de chambres, avec l'intervalle de jours où il est valable. Une grille complète répéterait la même valeur pour chaque jour sans mouvement.

ClickHouse reste la base de restitution : il répond aux tableaux de bord, le lakehouse garde l'histoire.

## Conséquences
- Rejouer un lot ne change rien, et une correction tardive remplace l'ancienne ligne. Deux tests le vérifient.
- Le simulateur sert d'oracle : les tables gold sont comparées à ses tableaux, cellule par cellule.
- Spark est lent sur de petits volumes. À cette taille, DuckDB irait plus vite sur une seule machine. Le choix se justifie par la portabilité vers un cluster, pas par la vitesse ici.
- Le job Databricks est décrit dans `databricks.yml`. Il n'a jamais été déployé : aucun espace de travail n'est rattaché au projet.
