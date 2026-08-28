# **MindMapTool**

A tool that allows users to upload text and extracts important concepts through a self-curated, multi-stage NLP pipeline designed to identify and organize key concepts from articles. Its features include:

- Concept extraction: Uses spaCy dependency parsing, noun/proper-noun patterns, heading relevance, and phrase filtering to identify candidate concepts.
- LLM paraphrasing: Converts extracted evidence into concise concepts while preserving the original meaning.
- Semantic representation: Encodes concepts using all-MiniLM-L6-v2 sentence embeddings.
- Clustering: Uses cosine-distance agglomerative clustering to group semantically related concepts.
- Cluster refinement: Merges small clusters using centroid-level cosine similarity.
