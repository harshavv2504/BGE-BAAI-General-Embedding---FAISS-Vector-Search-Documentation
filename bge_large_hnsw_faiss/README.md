# BGE Large HNSW FAISS Project

An ultra-fast document search system using BAAI's `bge-large-en-v1.5` model with HNSW FAISS index for lightning-fast approximate similarity search. This project delivers the **highest accuracy among free embedding models** with an MTEB score of 64.23.

## 🏆 Features

- **Highest Quality**: MTEB score of 64.23 (best among free models)
- **Large Embeddings**: 1024-dimensional vectors for superior semantic understanding
- **Instruction-Aware**: Optimized embeddings with instruction prefixes for better retrieval
- **Advanced Search**: Filtering, reranking, and similarity-based search capabilities
- **Dual Document Support**: Main document + FAQ with specialized chunking
- **HNSW Index**: Ultra-fast approximate search with logarithmic complexity
- **Interactive Chatbot**: Real-time question answering with advanced features
- **Performance Monitoring**: Comprehensive timing and quality metrics
- **GPU Acceleration**: Automatic GPU detection and utilization

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Install from common requirements
pip install -r ../requirements.txt
```

### 2. Build Index

```bash
# Default: HNSW index (ultra-fast approximate search)
python build_index.py

# Advanced options
python build_index.py --index-type hnsw --no-optimize
```

### 3. Start Chatbot

```bash
python chatbot.py
```

### 4. Test Search System

```bash
python document_search.py
```

## 📊 Model Specifications

| Feature | Value |
|---------|-------|
| **Model** | BAAI/bge-large-en-v1.5 |
| **Dimensions** | 1024 |
| **MTEB Score** | 64.23 (highest among free models) |
| **Parameters** | ~335M |
| **Context Length** | 512 tokens |
| **Memory Usage** | ~1.3GB |
| **Quality** | Excellent for retrieval tasks |

## 🎯 Performance Comparison

| Model | MTEB Score | Dimensions | Speed | Quality |
|-------|------------|------------|-------|---------|
| **bge-large-en-v1.5** | **64.23** | 1024 | Medium | **Excellent** |
| bge-base-en-v1.5 | 63.55 | 768 | Fast | Very Good |
| e5-large-v2 | 62.25 | 1024 | Medium | Very Good |
| all-MiniLM-L6-v2 | 58.80 | 384 | Fast | Good |
| OpenAI ada-002 | 61.0 | 1536 | API | Good |

## 🛠️ Available Scripts

### Core Scripts
- `build_index.py` - Build and save FAISS index with optimization
- `document_search.py` - Search interface with advanced features
- `chatbot.py` - Interactive chatbot with filtering and commands

### Configuration Options

#### Build Index Options
```bash
python build_index.py --help

Options:
  --index-type {flat,ivf,hnsw,pq}  FAISS index type (default: hnsw)
  --main-doc PATH                  Path to main document
  --faq-doc PATH                   Path to FAQ document
  --no-optimize                    Skip chunk optimization
```

#### Index Types
- **HNSW**: Graph-based search, excellent for large datasets (default)
- **Flat**: Exact search, highest accuracy, best for BGE Large quality
- **IVF**: Approximate search, good speed/accuracy balance
- **PQ**: Memory-efficient, good for very large datasets

## 🔍 Search Features

### Basic Search
```python
from document_search import BGELargeDocumentSearch

search = BGELargeDocumentSearch()
search.load_index()
results = search.search("What services does IndiVillage offer?", k=5)
```

### Advanced Search with Filtering
```python
# Search FAQ documents only
faq_results = search.advanced_search(
    "What services does IndiVillage offer?", 
    k=10, 
    rerank_k=3, 
    filter_type="FAQ"
)

# Search main document only
main_results = search.advanced_search(
    "What services does IndiVillage offer?", 
    filter_type="MAIN"
)
```

### Similarity Search
```python
# Find similar chunks to a specific chunk
similar = search.get_similar_chunks(chunk_id="5", k=3)
```

## 🤖 Interactive Chatbot

The chatbot supports advanced commands:

### Basic Usage
```
❓ Your question: What services does IndiVillage offer?
```

### Filtered Search
```
❓ Your question: faq What services does IndiVillage offer?
❓ Your question: main What services does IndiVillage offer?
```

### System Commands
- `help` - Show all commands
- `info` - Display model information
- `benchmark` - Run performance test
- `quit` - Exit chatbot

## 📈 Performance Metrics

### MTEB Benchmark Breakdown
- **Retrieval Score**: 54.29
- **Clustering Score**: 46.08
- **Pair Classification**: 87.12
- **Overall MTEB**: 64.23

### Speed Benchmarks
- **Embedding Generation**: ~50-100 texts/second (GPU)
- **Search Latency**: ~10-50ms per query
- **Index Building**: ~100-200 vectors/second

## 🏗️ Architecture

```
bge_large_faiss_project/
├── src/
│   ├── bge_large_embedder.py      # BGE Large model integration
│   ├── document_chunker.py        # Advanced document preprocessing
│   └── faiss_indexer.py          # Optimized FAISS operations
├── data/
│   ├── IndiVillage_Tech_Solutions_Overview.txt
│   └── faq.txt
├── models/                        # Generated indexes and metadata
├── build_index.py                 # Index building with optimization
├── document_search.py             # Advanced search interface
├── chatbot.py                     # Interactive chatbot
└── README.md
```

## 🎯 Use Cases

### Ideal For:
- **High-Quality Semantic Search**: When accuracy is paramount
- **Production RAG Systems**: Retrieval-Augmented Generation applications
- **Complex Question Answering**: Multi-step reasoning queries
- **Research Applications**: Academic and research-oriented retrieval
- **Document Analysis**: Deep semantic understanding of content

### Advantages Over Other Models:
- **Highest accuracy** among free models
- **Instruction-aware embeddings** for better retrieval
- **Excellent clustering** capabilities
- **Strong pair classification** performance
- **Optimized for retrieval** tasks specifically

## 🔧 Advanced Configuration

### Chunk Optimization
The system automatically optimizes chunks for BGE Large's 512-token context:
- Splits long chunks with overlap
- Preserves sentence boundaries
- Adds comprehensive metadata
- Estimates token usage

### GPU Acceleration
```python
# Automatic GPU detection
embedder = BGELargeEmbedder()  # Uses GPU if available
embedder.benchmark_performance()  # Test different batch sizes
```

### Index Optimization
```python
# Optimize search parameters
indexer.optimize_search_params(query_embeddings)
```

## 📊 Quality Assurance

### Embedding Quality
- Automatic normalization for optimal similarity search
- Instruction prefixes for query vs. passage differentiation
- Comprehensive metadata tracking
- Token estimation and validation

### Search Quality
- Multiple index types for different use cases
- Advanced reranking capabilities
- Filtering by document type
- Similarity-based recommendations

## 🚨 Troubleshooting

### Common Issues

1. **Out of Memory**
   ```
   RuntimeError: CUDA out of memory
   ```
   Solution: Reduce batch size or use CPU-only mode

2. **Index Not Found**
   ```
   FileNotFoundError: Index not found
   ```
   Solution: Run `python build_index.py` first

3. **Slow Performance**
   - Use GPU acceleration if available
   - Optimize batch sizes with `benchmark_performance()`
   - Consider HNSW index for large datasets

## 📚 Additional Resources

- [BGE Large Model Card](https://huggingface.co/BAAI/bge-large-en-v1.5)
- [BAAI GitHub Repository](https://github.com/FlagOpen/FlagEmbedding)
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- [FAISS Documentation](https://faiss.ai/)
- [Sentence Transformers Guide](https://www.sbert.net/)

## 🤝 Contributing

1. Test different index configurations
2. Optimize chunking strategies
3. Add new search features
4. Improve performance benchmarks
5. Enhance documentation

## 📄 License

This project is part of the FAISS comparison framework. BGE Large model is available under MIT License.

---

**🏆 BGE Large delivers the highest quality among free embedding models - perfect for applications where accuracy matters most!**
