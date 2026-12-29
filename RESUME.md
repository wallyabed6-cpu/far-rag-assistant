# FAR/DFARS RAG Assistant

[Live demo](https://far-rag-assistant.streamlit.app/) · [GitHub](https://github.com/wallyabed6-cpu/far-rag-assistant) · [Pilot results](results/pilot/summary.csv)

- Built and deployed a Python RAG assistant with Streamlit, ChromaDB and BM25, indexing 4,793 FAR and DFARS sections across 99 parts and linking answers to source passages.
- Evaluated 12 configurations on five pilot questions. Hybrid and vector search tied for best retrieval Hit@5 (4/4), and all runs declined the single out-of-scope question (1/1 abstention recall).
- Analyzed 60 responses in pandas. Under automated grading, hybrid search outscored vector search with 200-word passages (3/5 vs. 2/5) and tied at 400 words (3/5 each).
