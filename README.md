# Assistant IA & Data Science – RAG

## 1. Présentation du projet

L’Assistant IA & Data Science est une application locale de **Retrieval-Augmented Generation (RAG)** qui répond à des questions sur le Machine Learning, le Deep Learning et le NLP à partir d’un corpus PDF indexé localement.

Le système :

1. récupère les passages pertinents dans ChromaDB ;
2. construit un prompt fondé sur ces passages ;
3. génère une réponse avec un LLM local via Ollama ;
4. affiche les sources utilisées (nom du PDF et page).

La version actuelle du dépôt utilise le **corpus actif Option A** : 3 documents, 36 pages.

## 2. Objectifs du projet

- Fournir des réponses fondées sur des documents locaux.
- Construire un pipeline RAG modulaire : chargement, nettoyage, découpage, embeddings, récupération et génération.
- Exposer le pipeline via une interface Streamlit simple.
- Afficher les sources et un mode diagnostic pour inspecter les passages récupérés.
- Fournir une fiche-réponse académique au format PDF.

## 3. Fonctionnalités principales

- Chargement des PDF via PyMuPDF.
- Nettoyage du texte et découpage avec `RecursiveCharacterTextSplitter`.
- Embeddings locaux via Ollama (`nomic-embed-text`).
- Index vectoriel persistant dans ChromaDB (distance cosinus).
- Récupération sémantique top-k avec seuil de similarité.
- Génération de réponses via Ollama (`qwen3:1.7b`).
- Interface de chat Streamlit avec historique et bouton d’effacement.
- Affichage des sources `PDF + page`.
- Mode diagnostic activable depuis la barre latérale.

## 4. Technologies utilisées

- Python 3.11+ (testé avec Python 3.13)
- Streamlit
- PyMuPDF
- LangChain Text Splitters
- Ollama
- ChromaDB
- python-dotenv
- pytest

## 5. Architecture RAG

Pipeline :

1. Lire `data/corpus_manifest.json` pour identifier les PDF actifs.
2. Charger les PDF avec PyMuPDF.
3. Nettoyer et découper le texte en chunks avec métadonnées.
4. Générer les embeddings avec Ollama.
5. Stocker les vecteurs dans ChromaDB.
6. Embedding de la question puis récupération des top-k passages.
7. Filtrage selon `SIMILARITY_THRESHOLD`.
8. Construction du contexte et du prompt avec libellés source/page.
9. Génération de la réponse finale via Ollama.
10. Affichage de la réponse, des sources et du diagnostic optionnel.

Le point d’entrée d’indexation est `src/index_corpus.py`.

## 6. Structure actuelle du dépôt

```text
AI-DataScience-RAG/
├── .vscode/
│   └── settings.json
├── data/
│   ├── SOURCES.md
│   ├── corpus_manifest.json
│   └── *.pdf                    # PDF locaux, ignorés par git
├── database/                    # ChromaDB locale, ignorée par git
├── screenshots/
│   └── 01_interface_accueil.png
├── src/
│   ├── __init__.py
│   ├── context_builder.py
│   ├── document_loader.py
│   ├── embedding_service.py
│   ├── evaluator.py
│   ├── index_corpus.py
│   ├── llm_service.py
│   ├── retriever.py
│   ├── text_processor.py
│   └── vector_store.py
├── .env.example
├── .gitignore
├── app.py
├── Fiche_reponse_Mini_projet_RAG.pdf
├── README.md
└── requirements.txt
```

Remarque : dans l’état actuel du dépôt, les dossiers `tests/`, `docs/` et `evaluation/` ne sont pas versionnés. La fiche académique est fournie par `Fiche_reponse_Mini_projet_RAG.pdf`.

## 7. Prérequis

- Windows + PowerShell
- Python 3.11+
- Ollama installé et démarré localement
- Modèles Ollama :
  - `nomic-embed-text`
  - `qwen3:1.7b`

## 8. Installation

Depuis la racine du projet :

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Le fichier `.env` n’est jamais versionné.

## 9. Configuration Ollama

Installer puis démarrer Ollama, puis télécharger les modèles :

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:1.7b
ollama list
```

Paramètres par défaut fournis dans `.env.example` :

```text
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=qwen3:1.7b
EMBEDDING_MODEL=nomic-embed-text

CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K=4
SIMILARITY_THRESHOLD=0.65

CHROMA_PERSIST_DIRECTORY=database
CHROMA_COLLECTION_NAME=ai_datascience_documents
```

## 10. Corpus documentaire actif

Les métadonnées sont décrites dans :

- `data/corpus_manifest.json`
- `data/SOURCES.md`

Corpus actif : **3 documents, 36 pages** (conforme à la cible 15–40 pages).

| Document | Thème | Pages | Source |
|---|---|---:|---|
| `machine_learning.pdf` — *A Few Useful Things to Know about Machine Learning* (Pedro Domingos) | Machine Learning | 10 | https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf |
| `deep_learning.pdf` — *An Introduction to Convolutional Neural Networks* (Keiron O’Shea, Ryan Nash) | Deep Learning | 11 | https://arxiv.org/pdf/1511.08458.pdf |
| `nlp.pdf` — *Attention Is All You Need* (Vaswani et al.) | NLP / Transformer | 15 | https://arxiv.org/pdf/1706.03762.pdf |

Remarques :

- Les PDF sont ignorés par git (`data/*.pdf`) : ils doivent être téléchargés localement depuis les URL indiquées dans `data/SOURCES.md`.
- Seuls les documents listés dans `data/corpus_manifest.json` sont indexés.
- D’autres PDF peuvent rester présents localement dans `data/` sans faire partie du corpus actif.
- Aucune licence de redistribution n’est inventée ; les informations disponibles sont celles de `data/SOURCES.md`.

## 11. Indexer et lancer l’application

1. Indexer le corpus :

```powershell
.\.venv\Scripts\python.exe -m src.index_corpus
```

2. Lancer Streamlit :

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

3. Ouvrir l’URL affichée par Streamlit, généralement `http://localhost:8501`.

Commande courte si l’environnement `.venv` est déjà activé :

```powershell
python -m src.index_corpus
streamlit run app.py
```

## 12. Commandes de vérification utiles

Afficher les PDF présents dans `data/`, leur taille et leur nombre de pages :

```powershell
.\.venv\Scripts\python.exe -c "import pathlib, pymupdf; [print(f'{p.name:35} {p.stat().st_size/1024/1024:7.2f} MB  {len(pymupdf.open(p)):>4} pages') for p in sorted(pathlib.Path('data').glob('*.pdf'))]"
```

Afficher la collection ChromaDB réelle :

```powershell
@'
from src.vector_store import get_collection, get_collection_count
col = get_collection()
res = col.get(include=["metadatas", "embeddings"])
metas = res.get("metadatas", []) or []
embs = res.get("embeddings", [])
by = {}
for m in metas:
    s = (m or {}).get("source", "?")
    by[s] = by.get(s, 0) + 1
dim = len(embs[0]) if embs and embs[0] is not None else "N/A"
print(f"Collection : {col.name}")
print(f"Metadata   : {col.metadata}")
print(f"Vecteurs   : {get_collection_count(col)}")
print(f"Dimension  : {dim}")
print("Par source : " + ", ".join(f"{k}={v}" for k, v in sorted(by.items())))
'@ | .\.venv\Scripts\python.exe -
```

## 13. Tests

Le fichier `requirements.txt` contient `pytest`, mais le dossier `tests/` n’est pas inclus dans l’état actuel du dépôt. Aucun résultat de test n’est donc affirmé dans cette version du README.

Si les tests sont restaurés localement :

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## 14. Captures d’écran

Le dossier `screenshots/` contient la capture versionnée `01_interface_accueil.png`. Des captures supplémentaires peuvent être présentes localement pour la remise.

## 15. Limites

- La base ChromaDB locale n’est pas versionnée ; il faut indexer le corpus avant les questions.
- Le corpus actif couvre explicitement Machine Learning, Deep Learning et NLP. Il ne contient pas de document dédié à la Data Science dans l’Option A.
- Les documents sont en anglais. Les questions formulées avec les termes anglais présents dans le corpus donnent de meilleurs résultats ; le seuil `SIMILARITY_THRESHOLD` peut être ajusté dans `.env` si nécessaire.
- Les autorisations de redistribution des PDF ne sont pas explicitement confirmées ; les PDF ne sont pas versionnés.
- La qualité et la vitesse des réponses dépendent de la machine et des modèles Ollama locaux.
- L’interface ne contient pas de bouton d’indexation automatique.

## 16. Améliorations possibles

- Ajouter un bouton d’indexation dans l’interface.
- Ajouter un document Data Science court et vérifié au corpus.
- Restaurer/versionner les tests et les résultats d’évaluation.
- Ajouter une évaluation humaine plus large.
- Ajouter la mémoire conversationnelle et le RAG multi-tours.
- Ajouter un workflow CI.

## 17. Auteur

- **Mohamed Hamed Ibn Hadj Mohamed**
- Master SDIA — Projet NLP / RAG (2025-2026)
