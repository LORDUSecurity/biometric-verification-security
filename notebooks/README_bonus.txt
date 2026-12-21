BONUS — BLOC S2 : PROTECTION DES GABARITS (BioHashing, transformation révocable)
Projet intégrateur — Sécurité biométrique (S5) — CHAFIK Mohamed Amine — ESI Rabat — 2026–2027

CE QUE C'EST
  Bonus facultatif du descriptif (« un deuxième bloc complémentaire ») : deuxième bloc S2 qui
  évalue la menace 3 de la matrice T1 (vol ou divulgation de la base de gabarits), non évaluée
  dans le rapport principal.
  Principe : BioHashing à clé — une clé secrète par identité projette l'embedding 512-d sur une
  base orthonormée aléatoire et binarise le résultat ; le gabarit stocké est un code de
  512 bits = 64 octets (contre 2 048 octets pour T_u en float32). Vérification 1:1 : la sonde
  est codée sous la clé de l'identité revendiquée, similarité de Hamming s_BH >= theta*_BH
  (0,4376, calibré sur la validation par la même règle FAR_val <= 0,1 % que C0).

CONTENU
  Bonus_S2_BioHashing.ipynb  -> notebook exécuté (21 cellules, 11 cellules de code, 5 figures,
                                0 erreur) ; sorties réelles conservées dans le fichier.
  README_bonus.txt           -> ce fichier.

PRÉREQUIS
  Une seule voie, la même sur Kaggle, Colab ou PC : tout se récupère tout seul au premier appel.
  1) Bibliothèques (Python 3.10+ : numpy, pandas, scikit-learn, onnxruntime, matplotlib) : importées
     en tête de la première cellule ; préinstallées sur Kaggle et Colab.
     Sur un PC : pip install numpy pandas scikit-learn onnxruntime matplotlib kagglehub
  2) Données : LFW via sklearn.datasets.fetch_lfw_people(min_faces_per_person=6, resize=1.0,
     color=True) — aucun fichier à gérer, téléchargé automatiquement (~200 Mo, Internet requis),
     mis en cache par scikit-learn (~/scikit_learn_data).
  3) Modèle ONNX : model_face_embed.onnx (94 Mo, opset 17) est publié dans le dataset Kaggle public
     mohamedaminelord/modele-onnx-securite-biometrique et récupéré par kagglehub.dataset_download(...)
     dans la première cellule — même appel partout, sans fichier à téléverser ni chemin à régler,
     sans identifiant Kaggle ; sur un PC sans kagglehub : pip install kagglehub.
  4) Internet actif (téléchargement de LFW et du modèle) ; sur Kaggle : Settings > Internet ON.
  Durée : environ 2 min 30 sur CPU (embeddings ONNX des 3 transformations + BioHashing), sans GPU.

EXÉCUTION (Kaggle, Colab ou PC — aucune installation locale requise sur Kaggle/Colab)
  1) Ouvrir Bonus_S2_BioHashing.ipynb (Kaggle : File > Import Notebook ; Colab : File > Upload
     notebook ; PC : jupyter notebook dans ce dossier).
  2) Run All / Tout exécuter. Les sorties sont écrites dans resultats_bonus/ à côté du notebook
     (5 figures fig_bh_*.png et resultats_bonus_s2.json).
  Les résultats chiffrés sont identiques partout (graines fixes SEED = 42, KEYS_BASE = 2026).

RÉSULTATS CLÉS (notebook exécuté ; m = 512 bits)
  Repro. C0 (contrôle) : theta* 0,6217 ; EER test 1,78 % ; FAR 0,046 % ; FRR 14,10 % ; AUC 0,9981.
  S2 : theta*_BH 0,4376 ; EER test 1,97 % ; FAR test 0,042 % (23 FA / 54 747) ;
       FRR test 16,64 % (92 FR / 553) ; AUC 0,9977 ; gabarit 64 octets.
  Sensibilité m : 64 bits EER test 6,42 % ; 128 -> 3,11 % ; 256 -> 2,29 % ; 512 -> 1,97 %.
  Révocation (nouvelle clé) : s(ancien, nouveau gabarit) = 0,0016 ± 0,0446 ; 0 / 553 sonde
    révoquée acceptée par l'ancien gabarit ; après révocation EER 2,01 %, FAR 0,044 %, FRR 17,54 %.
  Non-associabilité (2 applications, clés indépendantes) : AUC de liaison 0,4972 ;
    même identité 0,0004 ± 0,0452 ; |s| max 0,1680.
  Clé erronée : 0 / 553 acceptée. Identité revendiquée erronée : 1 / 553 (0,181 %).
  Clé compromise : T_hat = R_k b_u -> cos(T_hat, T_u) = 0,7990 ± 0,0089 ; 100 % des
    reconstructions au-dessus du seuil C0 theta* = 0,6217 -> la non-inversibilité est
    conditionnée au secret de la clé.
  Système final C1 + S2 (test) : FAR 0,020 % ; FRR 19,71 % ; latence 102,8 ms en moyenne
    (dont S2 : 0,071 ms encodage + 0,085 ms comparaison ; clé QR 512x512 : 324,0 ms une fois).

NOTES
  - Les clés sont dérivées du germe [2026, pid, salt, app] de façon déterministe UNIQUEMENT pour
    la reproductibilité : ce n'est pas une gestion de clés de production (module sécurisé / HSM
    et chiffrement de la base non évalués).
  - Ce bonus fait partie du pack pédagogique (livraison normale) ; il est distinct du lissage
    aléatoire C2 de l'application (dossier app/, qui agit sur la sonde, pas sur le gabarit).
  - Rapport final : annexe A (hors décompte des 10 pages). Soutenance : diapositive bonus.
  - Aucune image ni gabarit n'est livré ; les figures sont recréées par le notebook à partir de
    LFW téléchargé par scikit-learn.
