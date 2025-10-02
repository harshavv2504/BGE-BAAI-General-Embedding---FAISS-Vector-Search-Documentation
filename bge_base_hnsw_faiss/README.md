# BGE Base HNSW FAISS Project

A ultra-fast document search system using BAAI's `bge-base-en-v1.5` model with HNSW FAISS index for lightning-fast approximate similarity search.

## 🚀 Features

- **BGE Embeddings**: Uses BAAI/bge-base-en-v1.5 model (768 dimensions)
- **High Performance**: MTEB score of 63.55 across 56 tasks
- **Dual Document Support**: Handles both main company documents and FAQ pairs
- **Specialized Chunking**: Different chunking strategies for different document types
- **HNSW FAISS Index**: Ultra-fast approximate similarity search with logarithmic complexity
- **Interactive Chatbot**: Real-time query interface with latency measurement
- **Local Processing**: No API costs, runs entirely locally

## 📁 Project Structure

```
bge_faiss_project/
├── src/
│   ├── bge_embedder.py          # BGE model integration
│   ├── document_chunker.py     # Document chunking strategies
│   └── faiss_indexer.py        # FAISS index management
├── data/
│   ├── IndiVillage_Tech_Solutions_Overview.txt
│   └── faq.txt
├── models/                     # Generated index files
├── build_index.py             # Index building script
├── document_search.py         # Search interface
├── chatbot.py                 # Interactive chatbot
├── compare_all_systems.py     # Compare all three systems
└── README.md                  # This file
```

## 🛠️ Setup

### 1. Install Dependencies

```bash
# From the main FAISS directory
pip install -r requirements.txt
```

### 2. Build the Index

```bash
cd bge_faiss_project
python build_index.py
```

This will:
- Process both documents with specialized chunking
- Generate embeddings using BAAI/bge-base-en-v1.5 model
- Create a FAISS index with 768-dimensional vectors
- Save the index and metadata to the `models/` folder

## 🔍 Usage

### Interactive Chatbot

```bash
python chatbot.py
```

### Programmatic Search

```python
from document_search import BGEDocumentSearch

# Initialize search system
search = BGEDocumentSearch()
search.load_index()

# Search for relevant content
results = search.search("What services does IndiVillage offer?", k=3)

for result in results:
    print(f"Score: {result['score']:.4f}")
    print(f"Type: {result['document_type']}")
    print(f"Content: {result['text']}")
```

### Test Search System

```bash
python document_search.py
```

### Compare All Systems

```bash
python compare_all_systems.py
```

## 🧠 Model Details

- **Embedding Model**: BAAI/bge-base-en-v1.5
- **Dimensions**: 768
- **MTEB Score**: 63.55 (average across 56 tasks)
- **Index Type**: HNSW (ultra-fast approximate search with logarithmic complexity)
- **Similarity Metric**: Inner Product (for normalized embeddings)
- **Max Sequence Length**: 512 tokens

## 📊 Performance Comparison

| Model | Dimensions | MTEB Score | Speed | Cost | Accuracy |
|-------|------------|------------|-------|------|----------|
| **BGE-base-en-v1.5** | 768 | 63.55 | Medium | Free | High |
| **all-MiniLM-L6-v2** | 384 | ~61.0 | Fast | Free | Good |
| **text-embedding-3-large** | 3072 | ~64.0 | Slow | Paid | Highest |

## 🔧 Configuration

### Index Types

You can modify the index type in `build_index.py`:

```python
# For exact search (best accuracy)
index_type='flat'

# For approximate search (faster for large datasets)
index_type='ivf'  # or 'hnsw'
```

### Chunking Strategy

- **Main Document**: Section-based chunking with larger chunks (1000+ chars)
- **FAQ Document**: Q&A pair chunking for direct question matching

## 💡 Key Advantages

1. **Better Performance**: Higher MTEB score than all-MiniLM-L6-v2
2. **More Dimensions**: 768 vs 384 provides richer semantic understanding
3. **Local Processing**: No API costs or internet dependency
4. **Good Balance**: Better accuracy than all-MiniLM-L6-v2 without being as heavy as BGE-large
5. **Open Source**: Free to use and modify

## 🆚 Why Choose BGE over Alternatives?

### vs Sentence Transformers (all-MiniLM-L6-v2):
- ✅ **Higher accuracy** (63.55 vs ~61.0 MTEB score)
- ✅ **More dimensions** (768 vs 384)
- ✅ **Better semantic understanding**
- ❌ Slightly larger model size

### vs OpenAI (text-embedding-3-large):
- ✅ **No API costs** (free to use)
- ✅ **Local processing** (no internet needed)
- ✅ **Faster for repeated queries**
- ❌ Lower dimensions (768 vs 3072)
- ❌ Slightly lower accuracy

## 🚨 Troubleshooting

### Common Issues

1. **Model Download**: First run will download the BGE model (~1.3GB)
2. **Memory Usage**: BGE model requires more RAM than all-MiniLM-L6-v2
3. **Index Not Found**: Run `python build_index.py` first
4. **Slow First Query**: Model loading takes time on first use

### Getting Help

- BGE Model Hub: https://huggingface.co/BAAI/bge-base-en-v1.5
- MTEB Leaderboard: https://huggingface.co/spaces/mteb/leaderboard
- BAAI GitHub: https://github.com/FlagOpen/FlagEmbedding

## 📈 Future Enhancements

- [ ] Support for BGE-large-en-v1.5 (1024 dimensions)
- [ ] Advanced index types (IVF, HNSW)
- [ ] Query expansion and reranking
- [ ] Multi-language support with BGE-m3
- [ ] Real-time index updates

## 🎯 Recommendation

**BGE-base-en-v1.5** is the **recommended choice** for most FAISS applications because it offers:

- **Best balance** of accuracy, speed, and cost
- **Higher performance** than all-MiniLM-L6-v2
- **No API costs** unlike OpenAI
- **Local processing** for privacy and speed
- **Proven performance** on MTEB benchmark

Perfect for production use cases where you need good accuracy without API dependencies!
