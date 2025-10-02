# 🚀 BGE FAISS Bundle

A comprehensive FAISS comparison framework featuring **BGE (BAAI General Embedding) models** with multiple index types for high-quality retrieval and performance benchmarking.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![FAISS](https://img.shields.io/badge/FAISS-Index%20Types-green.svg)](https://github.com/facebookresearch/faiss)
[![BGE](https://img.shields.io/badge/BGE-BAAI%20Models-orange.svg)](https://github.com/FlagOpen/FlagEmbedding)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📁 Bundle Contents

This bundle contains comprehensive BGE embedding models with multiple FAISS index types for different performance characteristics:

### 🎯 **BGE Base Models** - BAAI/bge-base-en-v1.5 (768D)
- **bge_base_flat_faiss**: Exact search with 100% accuracy
- **bge_base_hnsw_faiss**: Ultra-fast approximate search with logarithmic complexity
- **bge_base_ivf_faiss**: Balanced speed and accuracy with cluster-based indexing

### 🎯 **BGE Large Models** - BAAI/bge-large-en-v1.5 (1024D)
- **bge_large_flat_faiss**: Exact search with maximum quality
- **bge_large_hnsw_faiss**: Ultra-fast approximate search with highest quality
- **bge_large_ivf_faiss**: Balanced speed and accuracy with maximum quality

## 🏗️ Project Structure

```
bge_faiss_bundle/
├── bge_base_flat_faiss/                    # BGE Base with Flat index (exact search)
├── bge_base_hnsw_faiss/                    # BGE Base with HNSW index (ultra-fast)
├── bge_base_ivf_faiss/                     # BGE Base with IVF index (balanced)
├── bge_large_flat_faiss/                   # BGE Large with Flat index (exact search)
├── bge_large_hnsw_faiss/                   # BGE Large with HNSW index (ultra-fast)
├── bge_large_ivf_faiss/                    # BGE Large with IVF index (balanced)
├── documentation/                          # Model documentation
│   ├── bge-base-en-v1.5.md                # BGE Base complete documentation
│   ├── bge-base-en-v1.5-preview.md        # BGE Base preview
│   ├── bge-large-en-v1.5.md               # BGE Large complete documentation
│   └── bge-large-en-v1.5-preview.md       # BGE Large preview
├── requirements.txt                        # Bundle dependencies
├── .gitignore                             # Git ignore rules
└── README.md                              # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Install Dependencies
```bash
# Clone the repository
git clone <your-repo-url>
cd bge_faiss_bundle

# Install requirements
pip install -r requirements.txt
```

### 2. Choose Your Model and Index Type

#### For Exact Search (100% Accuracy):
```bash
# BGE Base with Flat index
cd bge_base_flat_faiss
python build_index.py
python chatbot.py

# BGE Large with Flat index
cd bge_large_flat_faiss
python build_index.py
python chatbot.py
```

#### For Ultra-Fast Search (HNSW):
```bash
# BGE Base with HNSW index
cd bge_base_hnsw_faiss
python build_index.py
python chatbot.py

# BGE Large with HNSW index
cd bge_large_hnsw_faiss
python build_index.py
python chatbot.py
```

#### For Balanced Performance (IVF):
```bash
# BGE Base with IVF index
cd bge_base_ivf_faiss
python build_index.py
python chatbot.py

# BGE Large with IVF index
cd bge_large_ivf_faiss
python build_index.py
python chatbot.py
```

## 🎯 Model and Index Comparison

### **BGE Base vs BGE Large**
| Feature | BGE Base | BGE Large |
|---------|----------|-----------|
| **Dimensions** | 768 | 1024 |
| **Parameters** | ~110M | ~335M |
| **Speed** | ⚡⚡⚡ Fast | ⚡⚡ Medium |
| **Quality** | ⭐⭐⭐ Good | ⭐⭐⭐⭐ Excellent |
| **Memory** | ~500MB | ~1.5GB |
| **Best For** | General use | High accuracy |

### **Index Type Performance**
| Index Type | Speed | Accuracy | Memory | Best For |
|------------|-------|----------|--------|----------|
| **Flat** | ⚡ Slow | ⭐⭐⭐⭐⭐ 100% | High | Exact search |
| **HNSW** | ⚡⚡⚡ Ultra-Fast | ⭐⭐⭐⭐ 95-99% | Medium | Speed-critical |
| **IVF** | ⚡⚡ Fast | ⭐⭐⭐⭐ 90-98% | Low | Balanced |

## 🔧 Key Features

### ✅ **Optimized for Retrieval**
- Both models are specifically trained for retrieval tasks
- Superior performance on search and question-answering
- Better than general-purpose embedding models

### ✅ **Pre-loaded Models**
- Models are loaded once at startup for optimal performance
- No repeated loading delays during queries
- Memory-efficient operation

### ✅ **FAISS Integration**
- Uses IndexFlatIP for exact similarity search
- Optimized for inner product similarity
- Fast and accurate results

### ✅ **Interactive Chatbot**
- Real-time query interface
- Context-aware responses
- Performance metrics display

## 📊 Performance Characteristics

### **BGE Base (768D)**
- **Speed**: ~50ms per query (after pre-loading)
- **Memory**: ~500MB RAM
- **Accuracy**: Excellent for most use cases
- **Recommended**: General retrieval, moderate resources

### **BGE Large (1024D)**
- **Speed**: ~100ms per query (after pre-loading)
- **Memory**: ~1.5GB RAM
- **Accuracy**: State-of-the-art retrieval quality
- **Recommended**: High-accuracy requirements

## 🎮 Usage Examples

### Building Indexes
```bash
# BGE Base
cd bge_base_faiss
python build_index.py

# BGE Large  
cd bge_large_faiss
python build_index.py
```

### Interactive Search
```bash
# Start chatbot for either model
python chatbot.py
```

### Programmatic Search
```python
from document_search import DocumentSearch

# Initialize search
search = DocumentSearch()
search.load_index()

# Search for documents
results = search.search("your query here", top_k=5)
```

## 🔍 When to Use Each Model

### **Choose BGE Base When:**
- ✅ You need good performance with moderate resources
- ✅ Speed is more important than maximum accuracy
- ✅ Working with general retrieval tasks
- ✅ Limited memory/CPU available

### **Choose BGE Large When:**
- ✅ You need maximum retrieval accuracy
- ✅ Quality is more important than speed
- ✅ Working with complex queries
- ✅ Sufficient computational resources available

## 🛠️ Customization

### Adding Your Own Data
1. Place your documents in the `data/` folder
2. Run `python build_index.py` to rebuild the index
3. Start using with `python chatbot.py`

### Modifying Search Parameters
Edit the search configuration in `document_search.py`:
- `top_k`: Number of results to return
- `similarity_threshold`: Minimum similarity score
- `chunk_size`: Document chunking size

## 📈 Benchmarking

Both projects include performance testing:
```bash
# Test BGE Base performance
cd bge_base_faiss
python test_performance.py

# Test BGE Large performance  
cd bge_large_faiss
python test_performance.py
```

## 🔗 Related Bundles

- **all_minilm_l6_v2_faiss_bundle**: Fast, lightweight models with multiple index types
- **e5_faiss_bundle**: Instruction-aware models for enhanced retrieval
- **openai_faiss_bundle**: API-based models with different dimensions

## 📚 Documentation

The `documentation/` folder contains detailed information about the BGE embedding models:
- **`bge-base-en-v1.5.md`** - Complete BGE Base model documentation
- **`bge-base-en-v1.5-preview.md`** - BGE Base quick preview
- **`bge-large-en-v1.5.md`** - Complete BGE Large model documentation
- **`bge-large-en-v1.5-preview.md`** - BGE Large quick preview

Each project folder also contains specific documentation:
- `bge_base_*/README.md` - BGE Base specific details
- `bge_large_*/README.md` - BGE Large specific details

## 🎯 Perfect For

- **Document Search**: Find relevant documents quickly
- **Question Answering**: Retrieve context for Q&A systems
- **Information Retrieval**: Search through knowledge bases
- **RAG Systems**: Retrieve context for language models
- **Semantic Search**: Find semantically similar content

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [BAAI](https://github.com/FlagOpen/FlagEmbedding) for BGE embedding models
- [Facebook Research](https://github.com/facebookresearch/faiss) for FAISS
- [Hugging Face](https://huggingface.co/BAAI) for model hosting
- [Sentence Transformers](https://www.sbert.net/) for the embedding framework

---

**🚀 Ready to build powerful retrieval systems with BGE models!**
