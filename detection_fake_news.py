# =============================================================================
# PROJET IA : Détection de Fake News
# Auteurs   : CAMARA Mamoudou, GNIRE Yarou, MOREIRA Nadine, NDIAYE Seydina Mouhamed
# Formation : Master 1 IA & Business — IA School Paris (2023-2024)
# Dataset   : data_FoR.csv — 78 134 articles (Kaggle, McIntire, Reuters, BuzzFeed)
# Modèles   : Régression Logistique, Arbre de Décision, Gradient Boosting,
#             Random Forest, Deep Learning (Embedding + GlobalAveragePooling)
# =============================================================================

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import warnings
warnings.filterwarnings("ignore")

# NLP & Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)

# Machine Learning
from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import GradientBoostingClassifier, RandomForestClassifier

# Deep Learning
try:
    import tensorflow as tf
    from tensorflow.keras.models              import Sequential
    from tensorflow.keras.layers             import Embedding, GlobalAveragePooling1D, Dense
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.callbacks          import EarlyStopping
    KERAS_AVAILABLE = True
    print(f"✅ TensorFlow {tf.__version__} détecté")
except ImportError:
    KERAS_AVAILABLE = False
    print("⚠️  TensorFlow non installé — pip install tensorflow")

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("muted")
print("✅ Imports chargés avec succès.")


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHARGEMENT DES DONNÉES
#    Dataset : data_FoR.csv
#    Colonnes : index | title | text | label (1=Vrai, 0=Fake)
# ─────────────────────────────────────────────────────────────────────────────

def generate_fake_news_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Génère un dataset synthétique simulant data_FoR.csv.
    Remplacer par : pd.read_csv("data_FoR.csv")
    Téléchargement : https://www.kaggle.com/datasets/
    """
    rng = np.random.default_rng(seed)

    fake_titles = [
        "SHOCKING: Secret government plan revealed by insider",
        "You won't believe what they are hiding from you",
        "BREAKING: Massive conspiracy uncovered by whistleblower",
        "Scientists BANNED from revealing this truth",
        "The media doesn't want you to know THIS",
        "ALERT: Hidden agenda exposed by anonymous source",
        "Exclusive: Deep state operation finally uncovered",
        "They lied to us all along about this",
        "Bombshell report: Everything you know is wrong",
        "URGENT: Critical information being suppressed",
    ]
    real_titles = [
        "Federal Reserve announces interest rate decision",
        "Study finds new treatment effective for disease",
        "Congress passes bipartisan infrastructure bill",
        "Scientists discover new species in Amazon rainforest",
        "Tech company reports quarterly earnings results",
        "Climate report shows rising temperatures globally",
        "Supreme Court issues ruling on major case",
        "International leaders meet to discuss trade policy",
        "New research links diet to heart health outcomes",
        "Market indices close higher after economic data",
    ]

    fake_texts = [
        "Anonymous sources confirm the deep state has been planning this for decades. "
        "Multiple whistleblowers have come forward with stunning evidence that mainstream "
        "media refuses to cover. The truth is finally being exposed.",
        "A leaked document obtained exclusively reveals shocking details about the "
        "government's secret program. Citizens are urged to share this before it's deleted.",
    ]
    real_texts = [
        "According to official data released Tuesday, the committee voted in favor of "
        "the proposed measure after weeks of deliberation. Officials confirmed the decision "
        "follows extensive review of scientific evidence.",
        "Researchers at the university published findings in the peer-reviewed journal, "
        "demonstrating statistically significant results across multiple controlled trials. "
        "The study involved over 10,000 participants.",
    ]

    records = []
    for i in range(n):
        label = rng.integers(0, 2)
        if label == 0:  # Fake
            title = fake_titles[i % len(fake_titles)]
            text  = fake_texts[i % len(fake_texts)]
        else:           # Real
            title = real_titles[i % len(real_titles)]
            text  = real_texts[i % len(real_texts)]

        # Ajout de variation
        title = title + f" #{i}"
        text  = text  + f" Report #{i} confirms additional details."
        records.append({"title": title, "text": text, "label": label})

    df = pd.DataFrame(records)

    # Injection de NaN (~0.8%)
    idx = rng.choice(df.index, size=int(0.008 * n), replace=False)
    df.loc[idx[:len(idx)//2], "title"] = np.nan
    df.loc[idx[len(idx)//2:], "text"]  = np.nan

    return df


# ── Chargement ────────────────────────────────────────────────────────────────
# PRODUCTION : décommenter pour les vraies données
# data = pd.read_csv("data_FoR.csv")
# data.drop(["Unnamed: 0"], axis=1, inplace=True)

data = generate_fake_news_data(n=5000)
print(f"\n📦 Dataset chargé : {len(data):,} articles")
print(f"   Colonnes : {list(data.columns)}")
print(data.head())


# ─────────────────────────────────────────────────────────────────────────────
# 2. NETTOYAGE & PRÉTRAITEMENT
# ─────────────────────────────────────────────────────────────────────────────

# Valeurs manquantes → chaîne vide
print(f"\nValeurs manquantes avant : {data.isnull().sum().sum()}")
data.fillna(" ", inplace=True)
print(f"Valeurs manquantes après : {data.isnull().sum().sum()}")

# Distribution des classes
print(f"\n📊 Répartition des labels :")
print(data["label"].value_counts().rename({1: "Vraies (1)", 0: "Fake News (0)"}))

# Concaténation title + text → article
data["article"] = data["title"] + " " + data["text"]
data.drop(["title", "text"], axis=1, inplace=True)

# Nettoyage textuel
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)       # URLs
    text = re.sub(r"@\w+|#\w+", "", text)             # @mentions, #hashtags
    text = re.sub(r"[^a-z\s]", "", text)              # caractères spéciaux
    text = re.sub(r"\s+", " ", text).strip()           # espaces multiples
    return text

data["article_clean"] = data["article"].apply(clean_text)
print("\n✅ Nettoyage textuel terminé.")
print(data[["article_clean", "label"]].head())


# ─────────────────────────────────────────────────────────────────────────────
# 3. VISUALISATION DES DONNÉES
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Analyse exploratoire — Dataset Fake News", fontsize=13, fontweight="bold")

# Distribution des classes
counts = data["label"].value_counts()
axes[0].bar(["Fake News (0)", "Vraies (1)"], counts.values,
            color=["#d7191c", "#1a9641"], edgecolor="white")
axes[0].set_title("Répartition des articles")
axes[0].set_ylabel("Nombre d'articles")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 30, f"{v:,}", ha="center", fontweight="bold")

# Longueur des articles
data["longueur"] = data["article_clean"].apply(lambda x: len(x.split()))
data.groupby("label")["longueur"].hist(ax=axes[1], bins=40, alpha=0.6,
                                        color=["#d7191c", "#1a9641"])
axes[1].set_title("Distribution de la longueur des articles")
axes[1].set_xlabel("Nombre de mots")
axes[1].legend(["Fake (0)", "Réel (1)"])

# Top mots les plus fréquents
from collections import Counter
all_words = " ".join(data["article_clean"]).split()
word_freq = Counter(all_words).most_common(15)
words, freqs = zip(*word_freq)
axes[2].barh(words[::-1], freqs[::-1], color="#2c7bb6")
axes[2].set_title("Top 15 mots les plus fréquents")
axes[2].set_xlabel("Fréquence")

plt.tight_layout()
plt.savefig("01_exploration_fakenews.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Figure 1 sauvegardée.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. SÉPARATION TRAIN / TEST & VECTORISATION TF-IDF
# ─────────────────────────────────────────────────────────────────────────────

X = data["article_clean"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n📊 Train : {len(X_train):,} | Test : {len(X_test):,}")

# Vectorisation TF-IDF (max 10 000 features)
tfidf = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), stop_words="english")
X_train_vect = tfidf.fit_transform(X_train)
X_test_vect  = tfidf.transform(X_test)
print(f"✅ TF-IDF vectorisation : {X_train_vect.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. MODÈLES DE MACHINE LEARNING
# ─────────────────────────────────────────────────────────────────────────────

models_ml = {
    "Régression Logistique"       : LogisticRegression(max_iter=1000, random_state=42),
    "Arbre de Décision"           : DecisionTreeClassifier(random_state=42),
    "Gradient Boosting Classifier": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Random Forest Classifier"    : RandomForestClassifier(n_estimators=100, random_state=42),
}

results_ml = {}

print("\n" + "═" * 60)
print("ENTRAÎNEMENT DES MODÈLES DE MACHINE LEARNING")
print("═" * 60)

for name, model in models_ml.items():
    print(f"\n⚙️  {name}...")
    model.fit(X_train_vect, y_train)
    y_pred = model.predict(X_test_vect)
    acc    = accuracy_score(y_test, y_pred)
    results_ml[name] = {
        "accuracy": acc,
        "y_pred"  : y_pred,
        "model"   : model,
    }
    print(f"  Accuracy : {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred,
                                target_names=["Fake (0)", "Réel (1)"]))


# ─────────────────────────────────────────────────────────────────────────────
# 6. MATRICES DE CONFUSION
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Matrices de Confusion — Modèles Machine Learning", fontsize=13, fontweight="bold")

for ax, (name, res) in zip(axes.flatten(), results_ml.items()):
    cm   = confusion_matrix(y_test, res["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Fake (0)", "Réel (1)"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}\nAccuracy: {res['accuracy']*100:.2f}%", fontsize=10)

plt.tight_layout()
plt.savefig("02_matrices_confusion.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Figure 2 sauvegardée.")


# ─────────────────────────────────────────────────────────────────────────────
# 7. MODÈLE DEEP LEARNING (Embedding + GlobalAveragePooling)
# ─────────────────────────────────────────────────────────────────────────────

if KERAS_AVAILABLE:
    print("\n" + "═" * 60)
    print("ENTRAÎNEMENT DU MODÈLE DEEP LEARNING")
    print("═" * 60)

    # Tokenisation
    NUM_WORDS  = 500
    MAX_LEN    = 50
    EPOCHS     = 20
    BATCH_SIZE = 32

    tokenize = Tokenizer(num_words=NUM_WORDS, oov_token="<OOV>")
    tokenize.fit_on_texts(X_train)
    tokenize_index = tokenize.word_index
    print(f"\n📖 Vocabulaire : {len(tokenize_index):,} mots uniques")

    # Séquences
    tokenize_train_seq = tokenize.texts_to_sequences(X_train)
    tokenize_test_seq  = tokenize.texts_to_sequences(X_test)

    tokenize_train_pad = pad_sequences(tokenize_train_seq, maxlen=MAX_LEN,
                                       padding="post", truncating="post")
    tokenize_test_pad  = pad_sequences(tokenize_test_seq, maxlen=MAX_LEN,
                                       padding="post", truncating="post")

    # Architecture du modèle (identique au rapport)
    model_dl = Sequential([
        Embedding(input_dim=NUM_WORDS, output_dim=16, input_length=MAX_LEN),
        GlobalAveragePooling1D(),
        Dense(6, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])

    model_dl.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model_dl.summary()

    # Entraînement
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    history = model_dl.fit(
        tokenize_train_pad, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(tokenize_test_pad, y_test),
        callbacks=[es],
        verbose=1,
    )

    # Évaluation
    loss_dl, acc_dl = model_dl.evaluate(tokenize_test_pad, y_test, verbose=0)
    print(f"\n✅ Deep Learning — Accuracy : {acc_dl * 100:.2f}%")

    # Courbes d'apprentissage
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Courbes d'apprentissage — Deep Learning", fontsize=13, fontweight="bold")

    axes[0].plot(history.history["accuracy"],     label="Train",      color="#2c7bb6", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Validation", color="#d7191c", linewidth=2)
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"],     label="Train",      color="#2c7bb6", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Validation", color="#d7191c", linewidth=2)
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("03_deep_learning_courbes.png", dpi=150, bbox_inches="tight")
    plt.show()

else:
    acc_dl = None
    print("⚠️  Deep Learning ignoré (TensorFlow non installé)")


# ─────────────────────────────────────────────────────────────────────────────
# 8. COMPARAISON FINALE DES MODÈLES
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "═" * 60)
print("TABLEAU COMPARATIF FINAL")
print("═" * 60)

comparison = {name: res["accuracy"] * 100 for name, res in results_ml.items()}
if acc_dl:
    comparison["Deep Learning (Embedding)"] = acc_dl * 100

df_comparison = pd.DataFrame.from_dict(
    comparison, orient="index", columns=["Accuracy (%)"]
).sort_values("Accuracy (%)", ascending=False)

print(df_comparison.round(2).to_string())

# Visualisation comparaison
fig, ax = plt.subplots(figsize=(10, 5))
colors = ["#1a9641" if i == 0 else "#2c7bb6" for i in range(len(df_comparison))]
bars = ax.barh(df_comparison.index, df_comparison["Accuracy (%)"],
               color=colors, edgecolor="white", height=0.6)
ax.set_xlim(85, 100)
ax.set_xlabel("Accuracy (%)", fontsize=11)
ax.set_title("Comparaison des modèles — Détection Fake News", fontsize=13, fontweight="bold")

for bar, val in zip(bars, df_comparison["Accuracy (%)"]):
    ax.text(val + 0.1, bar.get_y() + bar.get_height()/2,
            f"{val:.2f}%", va="center", fontweight="bold")

plt.tight_layout()
plt.savefig("04_comparaison_modeles.png", dpi=150, bbox_inches="tight")
plt.show()

best_model = df_comparison.index[0]
best_acc   = df_comparison.iloc[0, 0]
print(f"\n🏆 Meilleur modèle : {best_model} ({best_acc:.2f}%)")
print("\n✅ Analyse complète. 4 fichiers PNG générés.")
print("   → Prêt à être pushé sur GitHub 🚀")
