# Fichiers JSON de test : réponses OpenDataSoft simulées

≈ les fichiers `src/test/resources/__files/*.json` d'un projet Spring + WireMock.

Ces deux fichiers sont les réponses que le **faux endpoint** renvoie dans
`tests/test_openagenda_client_mock.py`. Ensemble, ils simulent une pagination
de 3 événements avec une taille de page de 2 :

| Fichier | Requête simulée | Contenu |
|---|---|---|
| `page_1.json` | `offset=0&limit=2` | `total_count: 3` + 2 événements |
| `page_2.json` | `offset=2&limit=2` | `total_count: 3` + 1 événement |

## Origine

Extraits d'un **vrai appel** à l'API (décembre 2026, filtre Essonne), triés par
`lastdate_end, uid` comme le ferait l'API. Les 57 champs de chaque
enregistrement sont conservés, avec les champs JSON encodés en chaîne, comme
dans la vraie réponse.

| uid | Événement | Pourquoi il est là |
|---|---|---|
| `79620918` | Fouilles archéologiques, château de Montlhéry | cas réel `"label": "Sur place"` en **chaîne simple** ; inscription par email |
| `62161834` | Rando-Patrimoine à Milly-la-Forêt | statut **annulé** ; `links` renseigné ; inscription par lien |
| `95422411` | Atelier « papiers à la colle », Brunoy | **2 créneaux** dans `timings` ; accessibilité ; inscription par téléphone |

## Simplifications et personnalisations

- Descriptions et `longdescription_fr` raccourcies (le HTML est gardé).
- Libellés `status` / `attendancemode` réduits au français et à l'anglais.
- Données de contact **anonymisées** : champs `contributor_*` à `null`,
  téléphones remplacés par `01 00 00 00 0x`, email par `contact@example.org`.
- `62161834` : le titre dit « ANNULÉ » mais l'API renvoyait le statut
  « Programmé ». Le statut est forcé à `{"id": 6, "label": {"fr": "Annulé"}}`
  pour tester un statut autre que « Programmé ».
- `95422411` : `accessibility` et `accessibility_label_fr` ajoutés pour couvrir
  ces champs.

Si tu modifies ces fichiers, garde `total_count` cohérent avec le nombre total
d'événements répartis dans les pages.
