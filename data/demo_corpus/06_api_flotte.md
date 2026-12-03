# AMR-200 – API du superviseur de flotte

> Documentation fictive créée pour la démonstration du projet grounded-rag.

## Authentification

L'API REST du superviseur est exposée sur le port 8443 en HTTPS. Chaque requête porte un jeton dans l'en-tête Authorization: Bearer. Les jetons expirent au bout de 12 heures et se renouvellent par POST /api/v1/auth/refresh.

## Créer une mission

Une mission se crée par POST /api/v1/missions avec un corps JSON contenant robot_id (facultatif), la liste ordonnée des waypoints et une priorité de 1 (basse) à 5 (urgente). Si robot_id est absent, le superviseur choisit le robot disponible le plus proche du premier waypoint. La réponse contient mission_id et le statut initial « queued ».

## Suivre une mission

GET /api/v1/missions/{mission_id} renvoie le statut : queued, running, paused, done, failed ou cancelled. Pour être notifié sans interroger l'API, enregistrer un webhook avec POST /api/v1/webhooks ; le superviseur envoie alors un événement à chaque changement de statut.

## Limites

L'API accepte au plus 20 requêtes par seconde et par jeton ; au-delà, elle répond avec le code HTTP 429. Une flotte est limitée à 50 robots par superviseur. Les missions terminées sont conservées 90 jours dans l'historique.
