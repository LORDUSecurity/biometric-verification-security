# Application de démonstration — vérification faciale 1:1 (livrable L2)

Application Streamlit du projet intégrateur « Sécurité biométrique » (ESI, S5) : elle intègre le système de
référence C0 (enrôlement + vérification 1:1 par similarité cosinus d'embeddings FaceNet), la défense C1
(contrôle de cohérence multi-transformations) et, en option, le lissage aléatoire C2.
Extracteur : InceptionResnetV1 préentraîné sur VGGFace2 (embedding 512-d normalisé L2), exporté en ONNX
(opset 17) et exécuté sur CPU par ONNX Runtime. Aucun entraînement n'est effectué.

L'application est fournie dans ce dossier `app/`, à côté du notebook exécuté `Notebook_Securite_Biometrique.ipynb`.

## Contenu

- `app.py` — interface Streamlit : enrôlement (1–2 images), sonde, scores, décisions C0 / C1 / C2.
- `app_config.json` — paramètres calibrés sur la validation : `theta_star`, `tau`, `sigma_rs`, `n_rs_app`, `theta_rs`.
- `requirements.txt` — streamlit, onnxruntime, numpy, pillow, kagglehub.
- `README.md` — cette notice.

Le modèle `model_face_embed.onnx` (94 Mo) n'est pas joint (taille) : au premier lancement, l'application le
télécharge automatiquement depuis le dataset Kaggle public `mohamedaminelord/modele-onnx-securite-biometrique`
via `kagglehub`, sans identifiant ni fichier à placer. On peut aussi le copier manuellement à côté de `app.py`.

## Installation et exécution

```
cd app
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur (http://localhost:8501). Internet est requis au premier lancement
(téléchargement du modèle, 94 Mo) ; les lancements suivants utilisent le cache local de kagglehub.

## Utilisation

1. Charger 1 ou 2 images d'enrôlement d'une identité (le gabarit T est la moyenne normalisée L2 de leurs embeddings).
2. Charger une image sonde.
3. Lire les scores et les décisions affichées :
   - `s` = cos(embedding sonde, T) ; décision **C0** : accepté si `s >= theta*` ;
   - `s_T1` (sonde après filtre médian 5×5), `s_T2` (sonde après décalage circulaire 2 px),
     `D(x) = max(|s - s_T1|, |s - s_T2|)` ; décision **C1** : accepté si `s >= theta*` et `D(x) <= tau` ;
   - en option, **C2** (lissage aléatoire) : moyenne de `N = 16` embeddings de la sonde bruitée (sigma = 0,03),
     accepté si `s_RS >= theta_RS`.
4. Chaque décision est affichée par un badge ACCEPTÉ / REJETÉ, avec le détail des scores et les images.

## Paramètres calibrés (validation uniquement)

| Paramètre | Valeur | Calage |
|---|---|---|
| `theta_star` (seuil C0) | 0,6217 | plus petit seuil de validation tel que FAR ≤ 0,1 % (60 identités, 325 sondes, 19 175 paires imposteurs) |
| `tau` (cohérence C1) | 0,1615 | quantile 99 % de D(x) sur les 325 comparaisons genuine de validation |
| `sigma_rs` / `n_rs_app` | 0,03 / 16 | bruit du lissage aléatoire C2 (N = 32 pour la calibration) |
| `theta_rs` (seuil C2) | 0,6229 | seuil de validation du score lissé (N = 32) |

Note : l'application lit tau = 0,1615 (quantile 99 % des 325 genuines de validation), tandis que l'évaluation C1
du notebook (section 6) utilise tau = 0,1569 ; les deux sont calibrés sur la validation et le D(x) du test réel
(0,0476) reste très inférieur aux deux.

## Test réel exécuté (même code, CPU)

Test exécuté dans le notebook (section 8.1) avec la fonction `verify()` de `app.py` et le même modèle ONNX :

- Même identité : s = 0,8441 | s_T1 = 0,8225 | s_T2 = 0,8917 | D = 0,0476 ≤ tau 0,1615 | C0 = C1 = True | s_RS = 0,8429 | C2 = True.
- Identité différente : s = −0,2665 | D = 0,0503 | C0 = C1 = C2 = False.
