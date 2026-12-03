# AMR-200 – Batterie et recharge

> Documentation fictive créée pour la démonstration du projet grounded-rag.

## Caractéristiques

Le robot embarque une batterie lithium-fer-phosphate (LiFePO4) de 48 V et 105 Ah, soit environ 5 kWh. L'autonomie typique est de 10 heures avec une charge de 100 kg et 8 heures à pleine charge (200 kg).

## Recharge automatique

Le robot rejoint seul sa station de charge lorsque l'état de charge descend sous 25 %, une fois sa mission en cours terminée. En dessous de 10 %, il abandonne la mission et rejoint immédiatement la station. La recharge de 20 % à 80 % prend 45 minutes avec le chargeur de 3 kW ; une charge complète prend environ 1 h 40.

Pour l'opportunité de charge, le superviseur peut envoyer le robot à la station dès qu'il est inactif plus de 3 minutes.

## Stockage et températures

Charger uniquement entre 0 °C et 45 °C. En cas d'arrêt prolongé de plus de 30 jours, stocker la batterie à environ 50 % de charge et la recompléter tous les 3 mois. Ne jamais laisser la batterie descendre sous 5 % : le système de gestion (BMS) la déconnecte alors pour la protéger, et seule une recharge sur le chargeur de service permet de la réactiver.

## Durée de vie

La batterie est garantie 3 000 cycles à 80 % de capacité résiduelle. Remplacer la batterie lorsque la capacité mesurée par le BMS passe sous 70 % de la capacité nominale.
