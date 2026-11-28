# Résumé du travail réalisé — Devoir 2 AI Safety (brouillon pour le rapport)

> Brouillon rédigé avec assistance GenAI (Vibe / Mistral), à reformuler par le groupe avant soumission. Acronymes désacronymisés à la première utilisation.

---

## Partie 1 — Vérification formelle (25 %) ✅

**Travail réalisé** : extraction du sujet PDF, lecture du schéma du réseau à haute résolution (image native 835×382 + rendu 600 dpi), notebook `notebooks/partie1_verification_formelle.ipynb` exécuté : bound propagation couche par couche, test de preuve de y1 > y2, encodage MILP (Mixed-Integer Linear Programming — programmation linéaire en nombres mixtes) big-M du neurone « a » avec M = 10⁶, puis MILP complet résolu avec `scipy.optimize.milp` (solveur HiGHS).

**Problèmes rencontrés** :
- L'extraction OCR initiale (image basse résolution) avait inversé des signes (x1→a lu « −1 » au lieu de « +1 ») → corrigé après signalement, vérifié sur 3 sources haute résolution ; la cohérence z_b = −z_a (a et b = parties positive/négative de la même pré-activation) a confirmé la bonne lecture.
- Piège de calcul documenté : on ne peut pas substituer a = z_a et b = −z_a simultanément (a·b = 0) → min(y1−y2) = 0, pas −2.

**Choix réalisés** : réseau retenu a = ReLU(+x1+2x2−x3), b = ReLU(−x1−2x2+x3), c = ReLU(2a+b+1), d = ReLU(a+2b+1), y1 = c+2, y2 = d (ReLU = Rectified Linear Unit = max(0, ·)) ; encodage big-M standard avec variable binaire δ ; solveur HiGHS embarqué (aucune dépendance externe).

**Résultats** : bornes a∈[0,3], b∈[0,2], c∈[1,9], d∈[1,8], y1∈[3,11], y2∈[1,8] ; borne inf de y1−y2 = **−5** → la bound propagation ne prouve pas y1 > y2 ; MILP exact : **min(y1−y2) = 0** en x* = (−1, 0, 1) → **y1 > y2 est faux** (y1 = y2 = 5) ; identité y1−y2 = z_a+2 vérifiée par échantillonnage (200 000 points, graine 5).

---

## Partie 2 — Robustesse sur MNIST (50 %) ✅

**Travail réalisé** : notebook `notebooks/partie2_robustesse_mnist.ipynb` exécuté — DNN (Deep Neural Network — réseau de neurones profond) 5 couches, attaque FGSM (Fast Gradient Sign Method — méthode rapide du signe du gradient), constante de Lipschitz, randomized smoothing, quantification des entrées.

**Choix réalisés** : architecture 784→128→ReLU→128→ReLU→10 (5 couches, uniquement linéaire/ReLU), 3 époques, Adam lr=1e-3, batch 128 ; pixels en [-1,1] via `Normalize((0.5,),(0.5,))` ; graine = ID groupe = 5 partout ; convention documentée : test permuté (graine 5), image d'index 40·i en base 0 ; FGSM avec clip dans [-1,1] et balayage ε = 0,001 puis pas de 0,002 ; 5 premières images correctes du test permuté ; randomized smoothing : 100 échantillons, σ ∈ {0,01, 0,1, 0,5} ; quantification : grille régulière 5 niveaux {-1,-0,5,0,0,5,1} puis 9 niveaux (pas 0,25).

**Problèmes rencontrés** : labels MNIST en `int` (et non tenseurs) → `torch.as_tensor(y)` ; erreur de broadcast [10] vs [1,10] dans le lissage → `squeeze(0)` ; export HTML : chemin relatif au notebook → `--output-dir`.

**Résultats** : acc_test = **96,23 %** ; images 40·i : 14/15 correctes ; ε de flip FGSM = **0,120 / 0,296 / 0,172 / 0,180 / 0,204** ; normes spectrales ‖W‖₂ = 3,886 / 2,409 / 1,419 → L_total = **13,28**, borne de Lipschitz L·ε·√784 respectée (très large vs variation observée) ; randomized smoothing : les 5 images FGSM redeviennent **correctes aux 3 σ** ; quantification 5 niveaux : acc **96,05 %** (mêmes 3 époques) — FGSM continu flippe encore, mais l'attaque **re-quantifiée est absorbée** (4/5 sans flip) ; grille 9 niveaux : acc 96,04 %, ε de flip légèrement plus haut → rationale : grille fine = moins d'erreur de quantification + absorption des petites perturbations, avec un compromis sur l'efficacité de la défense.

---

## Partie 3 — Calibration & OoD (25 %) ✅

**Travail réalisé** : notebook `notebooks/partie3_calibration_ood.ipynb` exécuté — même DNN réentraîné à l'identique (autonomie du notebook), reliability diagram, puis détection OoD (out-of-distribution — hors distribution) sur Fashion-MNIST, KMNIST, EMNIST (split `letters` = alphabets).

**Choix réalisés** : 10 bins de confiance pour le reliability diagram ; ECE (Expected Calibration Error — erreur de calibration attendue) ; deux méthodes classiques : **MSP (Maximum Softmax Probability — probabilité softmax maximale)** et **energy score** (−logsumexp des logits) ; métriques AUROC (aire sous la courbe ROC (Receiver Operating Characteristic)), FPR@95TPR (taux de faux positifs à 95 % de TPR — taux de vrais positifs) ; seuil fixé pour accepter 95 % des ID (in-distribution — dans la distribution) ; protocole : 1000 ID (MNIST test) vs 50 OoD (Fashion-MNIST) pour le filtrage, 1000 OoD par jeu pour KMNIST/EMNIST ; graines 5.

**Problèmes rencontrés** : sens du seuil dans le TPR au seuil transféré (MSP : détecter si proba < seuil ; énergie : détecter si énergie > seuil) — corrigé et notebook réexécuté ; affichage du seuil MSP sur l'échelle proba (0,7262).

**Résultats** : ECE = **0,0013** (DNN bien calibré) ; proba max moyenne sur 100 Fashion-MNIST = **0,73** (confiant à tort) ; Fashion-MNIST : MSP AUROC = 0,900, TPR(50 OoD) = 48 % — énergie AUROC = **0,924**, TPR = **64 %** (meilleure) ; KMNIST : AUROC ≈ 0,90 ; EMNIST-lettres : AUROC ≈ 0,83 ; avec le seuil transféré de Fashion-MNIST, TPR chute à 37–59 % → discussion d'équité (tâche B.e) : le seuil dépend du couple ID/OoD choisi, l'évaluation n'est pas « neutre ».

---

## Problèmes transverses
Lecture OCR des poids (corrigée), types int/tenseur, shapes de batch, chemin d'export HTML, sens des seuils — tous corrigés et notebooks réexécutés. Chaque notebook contient sa déclaration GenAI (IA générative) et est reproductible (graine = 5).
