# AMR-200 – Navigation et localisation

> Documentation fictive créée pour la démonstration du projet grounded-rag.

## Architecture logicielle

La navigation repose sur ROS 2 Humble et la pile Nav2. La localisation utilise AMCL sur une carte 2D d'occupation, fusionnée avec l'odométrie des roues et la centrale inertielle par un filtre de Kalman étendu (robot_localization). Le planificateur global est Smac Planner 2D ; le contrôleur local est le Regulated Pure Pursuit.

## Cartographie

Une nouvelle carte se crée avec slam_toolbox en mode synchrone. Conduire le robot en mode manuel à moins de 0,4 m/s, en refermant au moins une boucle par allée. La résolution de la carte est de 5 cm par pixel. La carte est enregistrée dans /opt/amr/maps sous la forme d'un fichier .pgm accompagné d'un fichier .yaml.

## Paramètres principaux

Les paramètres se trouvent dans le fichier nav2_params.yaml.

| Paramètre | Valeur par défaut | Rôle |
|---|---|---|
| desired_linear_vel | 1.2 | vitesse de croisière en m/s |
| lookahead_dist | 0.8 | distance de visée du Pure Pursuit en m |
| inflation_radius | 0.45 | marge autour des obstacles dans la costmap en m |
| xy_goal_tolerance | 0.05 | tolérance de position à l'arrivée en m |
| yaw_goal_tolerance | 0.1 | tolérance d'orientation à l'arrivée en rad |

Augmenter inflation_radius éloigne le robot des obstacles mais peut l'empêcher de passer dans les allées de moins de 1,2 m.

## Perte de localisation

Si la covariance de position dépasse 0,25 m² pendant plus de 5 secondes, le robot s'arrête et lève le code E-214. Pour relocaliser, placer le robot près d'un repère réfléchissant connu et envoyer la commande « relocaliser » depuis le superviseur, ou donner une pose initiale avec l'outil 2D Pose Estimate de RViz.
