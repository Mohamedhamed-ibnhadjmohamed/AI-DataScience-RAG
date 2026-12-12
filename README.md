# Assistant IA & Data Science – RAG

## 1. Présentation du projet
L'Assistant IA & Data Science est une application locale de Retrieval-Augmented Generation (RAG) qui répond à des questions sur le Machine Learning, le Deep Learning, le NLP et la Data Science à partir d'un corpus PDF sélectionné. Le système récupère les passages pertinents des documents dans ChromaDB, construit un prompt fondé sur ces passages, puis génère une réponse avec un LLM local via Ollama.

## 2. Objectifs du projet
- Fournir des réponses fondées sur des sources documentaires locales.
- Construire un pipeline RAG modulaire et testable (chargement, découpage, embeddings, récupération, génération).
- Exposer le pipeline via une interface de chat Streamlit simple.
- Afficher les sources (nom du PDF + page) et les détails de diagnostic de la récupération.
- Évaluer le comportement de récupération/génération avec un petit jeu de données vérifiable.

## 3. Fonctionnalités principales
- Chargement du corpus PDF et extraction du texte (PyMuPDF).
- Nettoyage du texte et découpage en passages avec chevauchement (LangChain text splitter).
- Embeddings locaux via Ollama (`nomic-embed-text`).
- Index vectoriel persistant dans ChromaDB (distance cosinus).
- Récupération sémantique avec top-k et filtrage par seuil de similarité.
- Génération de réponses fondées sur le contexte via Ollama (`qwen3:1.7b`).
- Interface de chat Streamlit avec historique de session.
- Affichage des sources (PDF + page) pour les réponses.
- Mode diagnostic (activable) affichant les passages récupérés vs filtrés, les distances/similarités et le contenu des passages.
- Module d'évaluation de base et fichiers reproductibles (jeu de données et rapport d'évaluation).

## 4. Technologies utilisées
- Python
- Streamlit
- PyMuPDF (import `pymupdf` ; compatibilité `fitz` dans l'environnement)
- LangChain Text Splitters
- Ollama (exécution locale des modèles)
- ChromaDB
- python-dotenv
- pytest

## 5. Architecture RAG
Pipeline :
1. Charger les PDF depuis `data/`
2. Extraire le texte page par page
3. Nettoyer et découper le texte
4. Générer les embeddings (Ollama `nomic-embed-text`)
5. Stocker les vecteurs + métadonnées dans ChromaDB
6. Générer l'embedding de la question et récupérer les top-k passages
7. Filtrer les passages selon le seuil de similarité
8. Construire le contexte/prompt fondé sur les sources (avec libellés source/page)
9. Générer la réponse avec Ollama (`qwen3:1.7b`)
10. Afficher la réponse + les sources (+ diagnostic optionnel)

Voir `docs/ARCHITECTURE.md` pour les détails et le diagramme Mermaid.

## 6. Structure du projet
```text
AI-DataScience-RAG/
├── app.py                      # Interface Streamlit
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── repence.md                  # Fiche-réponse académique
├── data/                       # Corpus PDF (PDF ignorés par git par défaut) + métadonnées
│   ├── SOURCES.md
│   └── corpus_manifest.json
├── database/                   # Persistance locale ChromaDB (générée, ignorée)
├── docs/
│   ├── ARCHITECTURE.md
│   ├── FINAL_AUDIT.md
│   └── INSTALLATION.md
├── evaluation/
│   ├── evaluation_dataset.json
│   └── results/
│       ├── evaluation_report.json
│       ├── evaluation_report.csv
│       ├── summary.json
│       └── summary.md
├── screenshots/                # Captures réelles de l'interface
│   └── 01_interface_accueil.png
├── src/
│   ├── __init__.py
│   ├── context_builder.py
│   ├── document_loader.py
│   ├── embedding_service.py
│   ├── evaluator.py
│   ├── index_corpus.py         # Point d'entrée pour l'indexation du corpus
│   ├── llm_service.py
│   ├── retriever.py
│   ├── text_processor.py
│   └── vector_store.py
└── tests/
    ├── test_app.py
    ├── test_context_builder.py
    ├── test_diagnostic_mode.py
    ├── test_document_loader.py
    ├── test_embedding_service.py
    ├── test_evaluator.py
    ├── test_llm_service.py
    ├── test_retriever.py
    ├── test_text_processor.py
    └── test_vector_store.py
```

## 7. Prérequis
- Windows + PowerShell (les commandes ci-dessous utilisent PowerShell)
- Python 3.11+ (testé avec Python 3.13 dans cet espace de travail)
- Ollama installé et démarré localement
- Modèles Ollama :
  - `nomic-embed-text`
  - `qwen3:1.7b`

## 8. Guide d'installation
Voir `docs/INSTALLATION.md` pour les étapes complètes. Démarrage rapide :

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## 9. Configuration d'Ollama
Installer/démarrer Ollama, puis télécharger les modèles requis :

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:1.7b
ollama list
```

Paramètres par défaut de `.env` :
- `OLLAMA_BASE_URL=http://localhost:11434`
- `LLM_MODEL=qwen3:1.7b`
- `EMBEDDING_MODEL=nomic-embed-text`

## 10. Corpus documentaire
Les métadonnées du corpus actif sont documentées dans :
- `data/SOURCES.md`
- `data/corpus_manifest.json`

Les 3 PDF actifs (Option A, corpus indexé) sont :
- `machine_learning.pdf` (A Few Useful Things to Know about Machine Learning) — 10 pages
- `deep_learning.pdf` (An Introduction to Convolutional Neural Networks) — 11 pages
- `nlp.pdf` (Attention Is All You Need) — 15 pages

**Total corpus actif : 3 documents, 36 pages** (conforme à la cible 15–40 pages).

Remarques :
- Les PDF sont ignorés par git (`data/*.pdf`) par défaut.
- Les notes de source/licence/redistribution sont documentées dans `data/SOURCES.md`.
- D'autres PDF peuvent être présents localement dans `data/`, mais seuls les documents listés dans `data/corpus_manifest.json` constituent le corpus actif indexé.
- Téléchargez les PDF actifs depuis les URL d'origine indiquées dans `data/SOURCES.md` et placez-les dans `data/`.

## 11. Lancer l'application
1. Indexer le corpus (requis avant de poser des questions) :
```powershell
.\.venv\Scripts\python.exe -m src.index_corpus
```

2. Démarrer Streamlit :
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

3. Ouvrir l'URL locale affichée par Streamlit (généralement `http://localhost:8501`).

## 12. Lancer les tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Dernière exécution vérifiée dans cet espace de travail : **71 réussis, 1 ignoré** (1 test d'intégration ignoré car la collection Chroma persistante n'était pas indexée).

## 13. Métriques d'évaluation
Ressources d'évaluation :
- Jeu de données : `evaluation/evaluation_dataset.json` (17 questions ; répondables/non répondables ; sources/pages attendues vérifiées par inspection manuelle des termes et pages)
- Module : `src/evaluator.py`
- Résultats : `evaluation/results/`

Exécution réelle de l'évaluation de récupération (évaluation historique, corpus précédent de 4 PDF documentés, `k=4`) :
- Hit Rate@4 : **0.7143**
- Recall@4 : **0.7143**
- MRR : **0.5893**

Échantillon réel de génération (4 questions, Ollama local, collection indexée temporaire) :
- Précision des citations (échantillon) : **0.25**
- Précision d'abstention (échantillon) : **0.75**

Important :
- Ces résultats portent sur un périmètre restreint (évaluation historique sur le corpus précédent : 4 PDF / 77 pages, 17 questions, petit échantillon de génération). Le corpus actif (Option A) est désormais de 3 documents / 36 pages.
- Le chevauchement de tokens est une heuristique lexicale uniquement (pas une mesure de qualité sémantique).
- Une évaluation humaine reste nécessaire pour l'exactitude, la pertinence, la clarté, la fidélité au contexte et la qualité des citations.

## 14. Captures d'écran
Le dossier `screenshots/` contient les captures réelles de l'interface utilisées pour la documentation/remise (ex. `screenshots/01_interface_accueil.png`).

## 15. Limites
- L'index Chroma persistant n'est pas préconstruit dans ce dépôt ; le corpus doit être indexé localement.
- Corpus et jeu d'évaluation de petite taille.
- Les autorisations de redistribution des PDF ne sont pas explicitement confirmées pour toutes les sources (les PDF ne sont pas versionnés).
- La qualité et la vitesse de génération du LLM local dépendent de la machine et du modèle Ollama.
- Aucun bouton d'indexation automatique dans l'interface (l'indexation se fait via un script/une commande).

## 16. Améliorations futures
- Ajouter une action d'indexation du corpus dans l'interface (avec confirmation explicite de l'utilisateur).
- Ajouter un jeu d'évaluation plus large, relu par des humains, et un scoring sémantique.
- Ajouter une mémoire de conversation et un RAG multi-tours.
- Ajouter la prise en charge d'autres formats de documents et de filtres sur les métadonnées.
- Ajouter un workflow CI pour les tests automatisés.

## 17. Auteur
- **ABDOULI Mohamed**
- **Mohamed Aziz Ben Ghorbel**
- Master SDIA — Projet NLP / RAG (2025-2026)
