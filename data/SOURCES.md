# Corpus Sources (Sprint 0 - Task 3)

This file documents the documentary corpus prepared for the **AI & Data Science Assistant** RAG project.

> **Important:** Metadata below is based on verifiable sources (URL checks and/or the source page/PDF).  
> **Redistribution note:** None of the selected PDFs were confirmed to have an explicit public redistribution license (e.g., CC BY). They are publicly accessible for reading/study, but **do not commit these PDFs to a public repository unless redistribution permission is explicitly confirmed**.

## Active Corpus (Option A)

### 1) machine_learning.pdf
- **Document title:** A Few Useful Things to Know about Machine Learning
- **Original source URL:** https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf
- **Source page / reference:** Author-hosted copy (Pedro Domingos, University of Washington)
- **Author / organization:** Pedro Domingos (Department of Computer Science & Engineering, University of Washington)
- **Main topic:** Machine Learning (practical ML lessons / fundamentals)
- **Language:** English
- **Page count:** 10
- **License / usage permission:** No explicit redistribution license found on the PDF/source page. Publicly accessible author-hosted academic paper; treat as copyrighted unless permission is confirmed.
- **Extractable text (PyMuPDF check):** Yes

### 2) deep_learning.pdf
- **Document title:** An Introduction to Convolutional Neural Networks
- **Original source URL (abstract):** https://arxiv.org/abs/1511.08458
- **Original PDF URL:** https://arxiv.org/pdf/1511.08458.pdf
- **Author / organization:** Keiron O'Shea, Ryan Nash
- **Main topic:** Deep Learning (Convolutional Neural Networks)
- **Language:** English
- **Page count:** 11
- **License / usage permission:** arXiv license listed as **arXiv.org nonexclusive-distrib 1.0** (license granted to arXiv to distribute). This is **not** an explicit public redistribution license.
- **Extractable text (PyMuPDF check):** Yes

### 3) nlp.pdf
- **Document title:** Attention Is All You Need
- **Original source URL (abstract):** https://arxiv.org/abs/1706.03762
- **Original PDF URL:** https://arxiv.org/pdf/1706.03762.pdf
- **Author / organization:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin
- **Main topic:** Natural Language Processing / Deep Learning (Transformer architecture)
- **Language:** English
- **Page count:** 15
- **License / usage permission:** arXiv license listed as **arXiv.org nonexclusive-distrib 1.0** (license granted to arXiv to distribute). This is **not** an explicit public redistribution license.
- **Extractable text (PyMuPDF check):** Yes

## Corpus Summary

- **Number of active documents:** 3
- **Active documents (indexed):** `machine_learning.pdf`, `deep_learning.pdf`, `nlp.pdf`
- **Total pages (active corpus):** 36
- **Languages:** English (all)
- **All active PDFs contain extractable text:** Yes (validated with PyMuPDF)

## Excluded from Active Corpus (present in `data/`, not indexed)

The following PDFs may remain in `data/` locally but are **not** part of the active manifest and must **not** be indexed:
- `data_science.pdf` (excluded from active corpus to respect the 15-40 page target)
- `deep_learning_small.pdf` (not part of the active corpus)
- `introduction_deep_learning.pdf` (not part of the active corpus)

## Requirements Check

| Requirement | Status | Notes |
|---|---|---|
| 3-5 PDF documents | ✅ | 3 active documents |
| Total ~15-40 pages | ✅ | 36 pages total |
| French or English | ✅ | English |
| At least one PDF with extractable text | ✅ | All 3 extractable |
| Public / authorized usage | ⚠️ | Publicly accessible; redistribution permission not explicitly confirmed |
| Original source URLs preserved | ✅ | Listed above |
| Covers ML / DL / NLP / Data Science | ⚠️ | ML, DL, NLP covered explicitly; Data Science not covered by a dedicated active document in this Option A selection |

## Manual Download Instructions (Reproducibility)

If `data/` PDFs are missing, download from the original URLs above and save with the same filenames:

- `data/machine_learning.pdf`
- `data/deep_learning.pdf`
- `data/nlp.pdf`

After download, validate with PyMuPDF (page count + text extraction) before using in the RAG pipeline.
