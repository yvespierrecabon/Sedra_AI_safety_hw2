# Historique d'Avancement - Projet AI Safety : Devoir 2 (Vérification formelle, Robustesse, Calibration/OoD (out-of-distribution — hors distribution))

> Suit le projet **Sedra_AI_safety_hw2** : Devoir 2 du cours « AI Safety – Concepts and Techniques » (Université d'Oldenbourg), sujet `docs/AISafety_HW2.pdf`. À mettre à jour régulièrement, en cohérence avec `docs/CONTEXT.md`. Le Devoir 1 était suivi dans le dépôt `Sedra_IA_safety` (même groupe, β = 5).

---

## **État Actuel du Projet**
*Snapshot de l'avancement global*

### **Informations à confirmer**
- [x] **ID du groupe (β) = 5** ✅ (confirmé au Devoir 1, même groupe) → graine **5**, images n° **40·i**
- [ ] **Notes visées** par partie (déclarées dans le ZIP)
- [ ] **Découpage des tâches** entre les 4 étudiants (Sedra + 3 coéquipiers)
- [ ] Inscription au **créneau d'oral** (16 ou 17 déc. 2026, feuille Google du sujet)

### **Partie 1 (25 %) — Vérification formelle**
- [x] Sujet extrait et traduit (`docs/AISafety_HW2_traduction_fr.md`), réseau relu depuis le schéma (poids corrigés en session 2, vérifiés 600 dpi)
- [x] **A.** Bound propagation : a∈[0,3], b∈[0,2], c∈[1,9], d∈[1,8], y1∈[3,11], y2∈[1,8]
- [x] **B.** y1 > y2 NON prouvable par bound propagation (borne inf de y1−y2 = −5 ≤ 0)
- [x] **C.** Encodage MILP (Mixed-Integer Linear Programming — programmation linéaire en nombres mixtes) du neurone « a » (z_a = x1+2x2−x3, big-M ReLU (Rectified Linear Unit), M = 10⁶) — écrit dans le notebook
- [x] **D. [Prog]** MILP du réseau complet (`scipy.optimize.milp`/HiGHS) → **min(y1−y2) = 0**, contre-exemple x* = (−1, 0, 1)
- [x] **E.** Conclusion exacte : **y1 > y2 est FAUX** (égalité y1 = y2 = 5 en (−1,0,1)) ; identité y1−y2 = z_a+2 vérifiée par échantillonnage

### **Partie 2 (50 %) — Robustesse (MNIST)**
- [x] **A.** DNN (Deep Neural Network — réseau de neurones profond) 5 couches (784→128→ReLU→128→ReLU→10), pixels [-1,1], shuffle graine 5, acc_test = 96,23 % (3 époques) ; images 40·i (i=1..15) du test permuté (graine 5) montrées, 14/15 correctes
- [x] **B.** FGSM (Fast Gradient Sign Method — méthode rapide du signe du gradient) sur 5 images correctes : ε_flip = 0,120 / 0,296 / 0,172 / 0,180 / 0,204 (clip [-1,1], ε balayé dès 0,001)
- [x] **C. [1,0]** ‖W‖₂ par couche = 3,886 / 2,409 / 1,419 → L_total = 13,28 ; borne L·ε·√784 respectée (très large) vs ‖Δsortie‖₂ observée
- [x] **D.** Randomized smoothing (100 éch., σ = 0,01 / 0,1 / 0,5) : les 5 images FGSM redeviennent **correctes** aux 3 σ ✅
- [x] **E. [1,0]** Quantification 5 niveaux {-1,-0,5,0,0,5,1} : acc 96,05 % (mêmes 3 époques, vs 96,23 % base) ; FGSM continu flippe encore (ε ≈ 0,14–0,31) mais l'attaque **re-quantifiée est absorbée** (4/5 pas de flip) ; grille 9 niveaux (pas 0,25) : acc 96,04 %, ε_flip légèrement plus haut — rationale documentée

### **Partie 3 (25 %) — Calibration & OoD (out-of-distribution — hors distribution)**
- [x] **A.** Reliability diagram MNIST (10 bins) tracé ; **ECE (Expected Calibration Error) = 0,0013** — DNN bien calibré
- [x] **B.a** Fashion-MNIST images 40·i (i=1..10) : prédiction + proba softmax affichées (grille)
- [x] **B.b** Histogramme des probas max sur 100 Fashion-MNIST (bins 0,1) : moyenne = 0,7296 (confiant à tort)
- [x] **B.c** Méthode 1 = **MSP (Maximum Softmax Probability)** : AUROC = 0,900, FPR@95TPR = 0,457, TPR(50 OoD, seuil 95% ID, proba ≥ 0,7262) = 48 %
- [x] **B.d [1,0]** Méthode 2 = **energy score** : AUROC = 0,924, FPR@95TPR = 0,337, TPR = 64 % → meilleure que MSP
- [x] **B.e [1,0]** Discussion équité rédigée (transfert de seuil) + chiffres B.f
- [x] **B.f [1,0]** KMNIST : AUROC 0,904 (MSP) / 0,911 (énergie), TPR seuil transféré 44 %/59 % ; EMNIST-letters : AUROC 0,836/0,821, TPR 37 %/42 %

### **Livrables**
- [ ] Notebooks exécutés (code + sorties) + exports HTML/PDF
- [ ] Rapport PDF avec déclaration GenAI
- [ ] Note visée par partie (PDF)
- [ ] Fichier texte avec le lien du repo
- [ ] ZIP envoyé à rohan.menon@uol.de
- [ ] Feuilles de contribution individuelles
- [ ] Cheat sheet commune pour l'oral

---

## **Objectifs Actuels**
- [ ] 🔍 **Priorité 1** : confirmer que β = 5 s'applique aussi au Devoir 2 (même groupe) et que la convention « image n° GROUP_ID·8·i » est comprise de la même façon
- [ ] **Priorité 2** : lancer la **Partie 1** (100 % local, CPU, rapide : bound propagation à la main + MILP avec scipy/HiGHS) — bon candidat pour démarrer
- [ ] **Priorité 3** : Partie 2 (entraînement DNN MNIST en CPU, puis FGSM/smoothing/quantification)
- [ ] **Priorité 4** : Partie 3 (calibration + OoD sur Fashion-MNIST/KMNIST/EMNIST)

---

## **Arborescence du Dépôt**
```
Sedra_AI_safety_hw2/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── AISafety_HW2.pdf                        # sujet officiel
│   ├── AISafety_HW2_traduction_fr.md            # traduction FR du sujet
│   ├── AISafety_HW2_explications_concepts.md   # concepts expliqués par partie
│   ├── CONTEXT.md                              # contexte persistant
│   └── AVANCEMENT.md                           # ce fichier
├── notebooks/                                  # notebooks exécutés (P1–P3)
├── scripts/                                    # outils (ex. MILP)
├── report/                                     # rapport et figures
└── setup/
    └── install_env.sh                          # venv .venv + PyTorch CPU
```
💡 Données (MNIST, Fashion-MNIST, KMNIST, EMNIST) téléchargées dans `data/`, hors repo (git-ignoré).

---

## **Points d'Attention**
- **Échéance stricte** : 15 décembre 2026, 12h00 heure d'Allemagne (ZIP à rohan.menon@uol.de).
- **Oral 16–17 déc.** : interrogation aléatoire de chaque membre → cheat sheet commune ; dérivation Partie 1 (A–C) et explication de FGSM à savoir refaire au tableau.
- **GenAI** : déclaration précise obligatoire dans le rapport (outil, sections/cellules, vérifications).
- **Reproductibilité** : graine = 5 (ID groupe), notebooks exécutés avec sorties, export HTML/PDF.
- **Partie 1** : M = 1 000 000 imposé pour le big-M ; la bound propagation peut ne pas conclure même si la propriété est vraie → le MILP tranche exactement.

---

## **Journal des Actions**
*(Ordre chronologique inverse)*

---

### **Session 1 — Mise en contexte du Devoir 2**

#### **Actions Réalisées**
- Extraction du sujet officiel `docs/AISafety_HW2.pdf` (7 pages, OCR) : consignes, barème, Parties 1–3.
- Lecture du schéma de la Partie 1 : entrées x1∈[-1,1], x2∈[0,1], x3∈[0,1] ; **a=ReLU(+x1+2x2−x3), b=ReLU(−x1−2x2+x3)** (z_b = −z_a) ; c=ReLU(2a+b+1), d=ReLU(a+2b+1) ; y1=c+2, y2=d.
- Création de `docs/CONTEXT.md` (contexte persistant) et de ce fichier ; `README.md`, `.gitignore`, `requirements.txt`, `setup/install_env.sh`.
- Rédaction de la traduction FR du sujet : `docs/AISafety_HW2_traduction_fr.md`.
- Rédaction des explications de concepts par partie : `docs/AISafety_HW2_explications_concepts.md`.
- Environnement sandbox : venv `.venv` (Python 3.12) avec torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy, scipy, matplotlib, pandas, scikit-learn, jupyter/nbconvert. MILP via `scipy.optimize.milp` (HiGHS). Réseau PyPI accessible ; données MNIST via torchvision à tester.
- Hypothèse retenue : **β = 5** (ID groupe confirmé au Devoir 1) → graine 5, images 40·i.

#### **Prochaines Actions Immédiates**
- Après `git pull` de l'utilisateur : décider par quoi commencer (proposition : Partie 1, 100 % local).
- Tester le téléchargement des datasets torchvision (MNIST d'abord).

---

### **Session 2 — Correction des poids de la Partie 1**

#### **Actions Réalisées**
- ⚠️ L'extraction OCR initiale (image 515×191) avait lu a = ReLU(−x1+2x2−x3), b = ReLU(x1+x2+x3) — signes erronés. L'utilisateur a signalé que x1→a semblait être **+1**.
- ✅ Vérification à haute résolution : image native embarquée dans le PDF (835×382), image uploadée par l'utilisateur, rendu 600 dpi de la page 3 → lecture convergente : **x1→a=+1, x2→a=+2, x3→a=−1, x1→b=−1, x2→b=−2, x3→b=+1**, soit z_b = −z_a (cohérence de conception : a et b = parties positive/négative de z_a). Couches suivantes inchangées : a→c=2, b→c=1, a→d=1, b→d=2 ; biais a=0, b=0, c=1, d=1 ; c→y1=1, d→y2=1 ; biais y1=2, y2=0.
- Correction propagée dans `CONTEXT.md`, `AVANCEMENT.md`, `AISafety_HW2_explications_concepts.md`.

### **Session 3 — Partie 1 : notebook exécuté (bound propagation + MILP)**

#### **Actions Réalisées**
- Création de `notebooks/partie1_verification_formelle.ipynb` (rédaction assistée GenAI, déclarée dans le notebook) : réseau, bound propagation couche par couche, test B, encodage big-M du neurone a (M = 10⁶), MILP complet résolu avec `scipy.optimize.milp` (HiGHS).
- Notebook **exécuté avec sorties enregistrées** + export HTML `report/partie1_verification_formelle.html`.
- Résultats : bornes a∈[0,3], b∈[0,2], c∈[1,9], d∈[1,8], y1∈[3,11], y2∈[1,8] ; **B** : borne inf(y1−y2) = −5 → pas de preuve ; **D/E** : min(y1−y2) = **0** (optimal HiGHS), contre-exemple x* = (−1, 0, 1), y1 = y2 = 5 → **y1 > y2 est faux** ; vérification par échantillonnage (200 000 points, graine 5) : identité y1−y2 = z_a + 2 (écart 4e-16).
- Mise à jour du tableau d'avancement Partie 1 (A–E ✅).

#### **Prochaines Actions Immédiates**
- Partie 2 : télécharger MNIST (torchvision), entraîner le DNN (≥ 5 couches, graine 5), tâches A–E.

### **Session 4 — Partie 2 : notebook robustesse MNIST exécuté**

#### **Actions Réalisées**
- Création de `notebooks/partie2_robustesse_mnist.ipynb` (GenAI assisté, déclaré) : chargement MNIST (pixels [-1,1]), DNN 5 couches entraîné 3 époques (graine 5), images 40·i, FGSM, Lipschitz, randomized smoothing, quantification 5 et 9 niveaux.
- Notebook **exécuté** + export HTML `report/partie2_robustesse_mnist.html`.
- Résultats : acc_test 96,23 % ; ε_flip FGSM ∈ [0,12 ; 0,30] ; L_total = 13,28 (borne Lipschitz respectée) ; smoothing restaure la bonne classe pour les 5 images aux 3 σ ; modèle quantifié ≈ même accuracy (96,05 %), attaque re-quantifiée absorbée 4/5.
- MNIST téléchargé dans `data/` (git-ignoré) ; torch 2.15.0+cpu.

#### **Prochaines Actions Immédiates**
- Partie 3 : calibration (reliability diagram) + OoD (Fashion-MNIST, KMNIST, EMNIST).

### **Session 5 — Partie 3 : notebook calibration & OoD exécuté**

#### **Actions Réalisées**
- Création de `notebooks/partie3_calibration_ood.ipynb` (GenAI assisté, déclaré) : même DNN réentraîné (graine 5, 3 époques, acc 96,23 %), reliability diagram + ECE, Fashion-MNIST (images 40·i, histogramme 100 images), détecteurs MSP et energy score (AUROC, FPR@95TPR, TPR@seuil 95% ID), évaluation KMNIST + EMNIST-letters.
- Notebook **exécuté** + export HTML `report/partie3_calibration_ood.html`. Datasets Fashion-MNIST/KMNIST/EMNIST téléchargés dans `data/`.
- Résultats : ECE = 0,0013 ; proba max moyenne OoD = 0,73 ; MSP AUROC 0,900 / énergie 0,924 (énergie meilleure) ; KMNIST AUROC ≈ 0,90, EMNIST-letters ≈ 0,83 ; le seuil fixé sur Fashion-MNIST ne transfère que partiellement (TPR 37–59 %) → argument pour B.e.
- Correction en cours de route : sens du seuil MSP/énergie dans le TPR au seuil transféré (TPR = score > seuil), vérifié.

- Rédaction de `report/resume_travail.md` : résumé par partie (travail, problèmes, choix, résultats) — brouillon GenAI à reformuler par le groupe.

#### **Prochaines Actions Immédiates**
- Livrables : rapport PDF (à partir de `report/resume_travail.md` + déclaration GenAI + notes visées), ZIP à rohan.menon@uol.de, cheat sheet pour l'oral.

---

## **Calendrier des Sessions**
- **Session 5** : Partie 3 terminée — notebook exécuté + export HTML (calibration, OoD Fashion-MNIST/KMNIST/EMNIST) ; brouillon `report/resume_travail.md` rédigé.
- **Session 4** : Partie 2 terminée — notebook exécuté + export HTML (DNN MNIST, FGSM, Lipschitz, smoothing, quantification).
- **Session 3** : Partie 1 terminée — notebook exécuté + export HTML (bound propagation + MILP, min(y1−y2) = 0).
- **Session 2** : correction des poids du réseau (Partie 1) après vérification 600 dpi — a = ReLU(+x1+2x2−x3), b = ReLU(−x1−2x2+x3).
- **Session 1** : mise en contexte Devoir 2 ; traduction + concepts + environnement sandbox.

---

## **Tags Utilisés**
- ✅ : Tâche terminée
- 🔍 : En cours
- ❌ : Bloquée
- 💡 : Contexte important
- ⚠️ : Problème / attention
- 👀 : Observation
- 📝 : Documentation

---

*Dernière modification : Session 1 — mise en contexte Devoir 2*
