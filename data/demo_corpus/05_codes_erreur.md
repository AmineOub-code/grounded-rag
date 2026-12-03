# AMR-200 – Codes d'erreur

> Documentation fictive créée pour la démonstration du projet grounded-rag.

## Lire un code

Les codes s'affichent sur l'écran du robot et dans le superviseur. La lettre indique la gravité : W pour un avertissement (le robot continue), E pour une erreur (le robot s'arrête et attend une action), F pour un défaut critique (intervention d'un technicien obligatoire).

## Liste des codes

| Code | Signification | Action |
|---|---|---|
| W-101 | état de charge inférieur à 25 % | aucune, le robot rejoindra sa station après la mission |
| W-130 | fenêtre de scanner sale | nettoyer la fenêtre du scanner indiqué |
| E-205 | chemin bloqué depuis plus de 60 s | dégager l'obstacle ; le robot reprend seul |
| E-214 | perte de localisation | relocaliser le robot (voir Navigation) |
| E-230 | roue patinante détectée | vérifier le sol et l'usure des roues |
| E-310 | surcharge du plateau, charge supérieure à 200 kg | retirer de la charge puis relancer la mission |
| F-402 | défaut de la carte de commande moteur | consigner le robot et remplacer la carte AMR-CB-12 |
| F-450 | température batterie supérieure à 60 °C | évacuer le robot de la zone, ne pas le recharger, appeler le support |

## Escalade

Si une même erreur E se répète plus de 3 fois en une heure, le superviseur la convertit en ticket de maintenance. Le support technique est joignable 24 h/24 ; joindre au ticket l'archive des journaux générée par la commande amr-logs --last 2h.
