# 📰 Détection de Fake News par IA — Machine Learning & Deep Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow)
![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-1.3-orange?logo=scikit-learn)
![Accuracy](https://img.shields.io/badge/Accuracy-95%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Complet-brightgreen)

## 📌 Présentation

Ce projet vise à **détecter automatiquement les fausses informations** (fake news) en comparant des algorithmes de machine learning classiques et un modèle de deep learning. Il a été réalisé dans le cadre du **Master 1 IA & Business — IA School Paris (2023-2024)**.

> *"Comment les algorithmes de classification peuvent-ils être employés pour repérer les fausses informations sur les réseaux sociaux ?"*

---

## 👥 Équipe

| Nom | Rôle |
|-----|------|
| **CAMARA Mamoudou** | Data Scientist |
| **GNIRE Yarou** | ML Engineer |
| **MOREIRA Nadine** | Data Analyst |
| **NDIAYE Seydina Mouhamed** | Chef de projet |

---

## 🎯 Objectifs

- Analyser 78 134 articles de presse (35 028 vrais / 37 106 fake)
- Prétraiter les données textuelles (nettoyage, tokenisation, TF-IDF)
- Comparer 4 algorithmes ML + 1 modèle Deep Learning
- Atteindre une **accuracy > 93%** sur les données de test

---

## 📂 Structure du Projet

```
detection-fake-news/
│
├── detection_fake_news.py          # Script principal complet
├── notebooks/
│   └── fake_news_analysis.ipynb   # Version Jupyter
├── data/
│   └── README_data.md             # Instructions téléchargement dataset
├── outputs/
│   ├── 01_exploration_fakenews.png
│   ├── 02_matrices_confusion.png
│   ├── 03_deep_learning_courbes.png
│   └── 04_comparaison_modeles.png
├── requirements.txt
└── README.md
```

---

## 📦 Dataset

- **Source** : Kaggle / McIntire / Reuters / BuzzFeed Political
- **Taille** : 78 134 articles — 4 colonnes
- **Colonnes** : `index` | `title` | `text` | `label`
- **Label** : 1 = Vrai | 0 = Fake News

---

## 🔬 Méthodologie

### 1. Prétraitement NLP
- Suppression des colonnes inutiles (`Unnamed: 0`)
- Remplacement des NaN par chaîne vide
- Concaténation `title + text` → variable `article`
- Nettoyage : URLs, @mentions, #hashtags, caractères spéciaux
- **Tokenisation** (500 mots max, `<OOV>` pour mots inconnus)
- **Padding** à longueur fixe de 50 tokens
- **Vectorisation TF-IDF** (10 000 features, bigrammes)

### 2. Split Train / Test
- 80% entraînement / 20% test
- Stratification pour équilibrer les classes

### 3. Modèles Comparés

| Modèle | Type | Accuracy |
|--------|------|----------|
| **Régression Logistique** | ML classique | **94.88%** 🥇 |
| Gradient Boosting Classifier | ML ensembliste | 93.93% |
| Random Forest Classifier | ML ensembliste | 93.15% |
| Arbre de Décision | ML classique | 93.02% |
| Deep Learning (Embedding) | Neural Network | 92.70% |

---

## 📈 Résultats

### Meilleur modèle : Régression Logistique (95%)

```
              precision  recall  f1-score  support
Fake (0)         0.96    0.94      0.95     7105
Réel (1)         0.94    0.96      0.95     7322
accuracy                           0.95    14427
```

### Conclusion
La **régression logistique** surpasse le modèle de deep learning sur ce problème de classification binaire. Pour des tâches NLP moins complexes avec des features TF-IDF bien construites, les modèles classiques restent compétitifs et beaucoup plus rapides à entraîner.

---

## 🚀 Installation & Utilisation

```bash
# Cloner le dépôt
git clone https://github.com/camara2493/detection-fake-news.git
cd detection-fake-news

# Installer les dépendances
pip install -r requirements.txt

# Lancer l'analyse
python detection_fake_news.py
```

### Données réelles
Télécharger `data_FoR.csv` sur [Kaggle](https://www.kaggle.com/) et décommenter :
```python
data = pd.read_csv("data_FoR.csv")
```

---

## 📦 Dépendances

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
tensorflow>=2.13
jupyter>=1.0
```

---

## 💡 Axes d'Amélioration

- [ ] Modèle BERT / CamemBERT pour classification NLP avancée
- [ ] Analyse de sentiment des articles
- [ ] API REST de prédiction avec FastAPI
- [ ] Interface web de vérification d'articles (Streamlit)
- [ ] Détection multilingue (français + anglais)

---

## 📚 Sources

- [Kaggle — Fake News Dataset](https://www.kaggle.com/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Scikit-learn Documentation](https://scikit-learn.org/)

---

## 👤 Auteur Principal

**Mamoudou Camara** — Data Scientist | Big Data & IA  
[LinkedIn](https://linkedin.com/in/mamoudou-camara) | [GitHub](https://github.com/camara2493)

*Projet de groupe — Master 1 IA & Business — IA School Paris (2023-2024)*
