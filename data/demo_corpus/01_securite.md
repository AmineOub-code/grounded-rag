# AMR-200 – Consignes de sécurité

> Documentation fictive créée pour la démonstration du projet grounded-rag. Le robot AMR-200 n'existe pas.

## Arrêt d'urgence

Le robot dispose de deux boutons d'arrêt d'urgence rouges, un à l'avant et un à l'arrière. Un appui coupe l'alimentation des moteurs de traction en moins de 50 ms et serre les freins électromagnétiques. Le calculateur de navigation reste alimenté afin de conserver la carte et les journaux.

Pour réarmer, tourner le bouton dans le sens horaire, vérifier que la zone est dégagée, puis appuyer sur le bouton bleu RESET pendant 2 secondes. Le robot ne redémarre jamais seul après un arrêt d'urgence : une mission doit être relancée depuis le superviseur.

## Zones de protection du scanner laser

Deux scanners laser de sécurité couvrent 360° autour du robot. Ils définissent trois champs :

- champ d'avertissement : jusqu'à 3,0 m, le robot ralentit à 0,5 m/s ;
- champ de ralentissement : jusqu'à 1,5 m, le robot ralentit à 0,3 m/s ;
- champ de protection : jusqu'à 0,6 m, le robot s'arrête (arrêt de catégorie 1).

Les dimensions des champs s'adaptent à la vitesse. Elles ne doivent être modifiées que par une personne habilitée, avec le logiciel de configuration du fabricant du scanner, puis validées par un essai d'arrêt documenté.

## Vitesse et charge

La vitesse maximale est de 1,5 m/s en allée dégagée et de 0,8 m/s dans les zones partagées avec des piétons. La charge utile maximale est de 200 kg, centre de gravité à moins de 40 cm au-dessus du plateau. Au-delà de 150 kg, l'accélération est automatiquement limitée à 0,3 m/s².

## Équipements de protection

Les opérateurs de maintenance portent des chaussures de sécurité et des gants. Toute intervention sous le capot exige la consignation : arrêt d'urgence enclenché, interrupteur principal sur OFF, cadenas personnel posé sur l'interrupteur.
