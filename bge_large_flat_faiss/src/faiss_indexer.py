"""
FAISS Indexer for BGE Large Embeddings
Handles FAISS index creation, saving, loading, and searching optimized for BGE Large.
"""

import faiss
import numpy as np
import pickle
from typing import List, Tuple, Dict, Any
import os
import time

class FAISSIndexer:
    """Handles FAISS index operations for BGE Large embeddings."""
    
    def __init__(self, embedding_dim: int = 1024):
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = None
        
        print(f"✅ FAISS Indexer initialized for {embedding_dim}D embeddings (BGE Large)")
    
    def build_index(self, embeddings: np.ndarray, metadata: List[Dict], 
                   index_type: str = "flat") -> None:
        """
        Build FAISS index from embeddings optimized for BGE Large.
        
        Args:
            embeddings: Array of embeddings
            metadata: List of metadata for each embedding
            index_type: Type of index ("flat", "ivf", "hnsw")
        """
        print(f"🔨 Building {index_type.upper()} index with {len(embeddings)} vectors...")
        print(f"📊 Embedding dimensions: {self.embedding_dim}")
        
        # Ensure embeddings are float32 and normalized
        embeddings = embeddings.astype(np.float32)
        
        # Verify embeddings are normalized (for Inner Product similarity)
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-6):
            print("⚠️ Embeddings are not normalized. Normalizing now...")
            embeddings = embeddings / norms[:, np.newaxis]
        
        start_time = time.time()
        
        if index_type.lower() == "flat":
            # Flat index - exact search, best for BGE Large quality
            self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product for normalized embeddings
            
        elif index_type.lower() == "ivf":
            # IVF index - approximate search with good speed/accuracy trade-off
            nlist = min(256, max(16, len(embeddings) // 20))  # Adaptive clusters for BGE Large
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist, faiss.METRIC_INNER_PRODUCT)
            
            # Train the index
            print(f"🎯 Training IVF index with {nlist} clusters...")
            self.index.train(embeddings)
            
        elif index_type.lower() == "hnsw":
            # HNSW index - graph-based approximate search, excellent for BGE Large
            M = 32  # Higher M for better accuracy with BGE Large
            self.index = faiss.IndexHNSWFlat(self.embedding_dim, M, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 400  # Higher for better quality
            self.index.hnsw.efSearch = 128  # Higher for better search quality
            
        elif index_type.lower() == "pq":
            # Product Quantization - memory efficient for large datasets
            m = 64  # Number of subquantizers (must divide embedding_dim)
            bits = 8  # Bits per subquantizer
            self.index = faiss.IndexPQ(self.embedding_dim, m, bits, faiss.METRIC_INNER_PRODUCT)
            
            print(f"🎯 Training PQ index with {m} subquantizers...")
            self.index.train(embeddings)
            
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        # Add embeddings to index
        print("📥 Adding embeddings to index...")
        self.index.add(embeddings)
        self.metadata = metadata
        
        build_time = time.time() - start_time
        
        print(f"✅ Index built successfully with {self.index.ntotal} vectors")
        print(f"⚡ Build time: {build_time:.2f} seconds")
        print(f"🚀 Indexing speed: {len(embeddings) / build_time:.1f} vectors/second")
    
    def save_index(self, index_path: str, metadata_path: str) -> None:
        """Save the index and metadata to files."""
        if self.index is None:
            raise ValueError("No index to save. Build an index first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        start_time = time.time()
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        save_time = time.time() - start_time
        index_size = os.path.getsize(index_path) / 1024 / 1024  # MB
        metadata_size = os.path.getsize(metadata_path) / 1024 / 1024  # MB
        
        print(f"✅ Index saved to {index_path} ({index_size:.2f} MB)")
        print(f"✅ Metadata saved to {metadata_path} ({metadata_size:.2f} MB)")
        print(f"⚡ Save time: {save_time:.2f} seconds")
    
    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load the index and metadata from files."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        start_time = time.time()
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        print(f"✅ Index loaded from {index_path}")
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        print(f"✅ Metadata loaded from {metadata_path}")
        
        load_time = time.time() - start_time
        
        print(f"📊 Index contains {self.index.ntotal} vectors")
        print(f"⚡ Load time: {load_time:.2f} seconds")
        
        return self.metadata
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for similar embeddings with optimizations for BGE Large.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            Tuple of (scores, indices)
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        # Ensure query is the right shape and type
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype(np.float32)
        
        # Normalize query embedding for Inner Product similarity
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
        
        # Search the index
        scores, indices = self.index.search(query_embedding, k)
        
        return scores[0], indices[0]
    
    def search_with_timing(self, query_embedding: np.ndarray, k: int = 5) -> Dict:
        """Search with detailed timing information."""
        start_time = time.time()
        
        scores, indices = self.search(query_embedding, k)
        
        search_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        return {
            'scores': scores,
            'indices': indices,
            'search_time_ms': search_time,
            'results_count': len(scores)
        }
    
    def get_index_info(self) -> Dict[str, Any]:
        """Get comprehensive information about the current index."""
        if self.index is None:
            return {"status": "No index loaded"}
        
        info = {
            "index_type": type(self.index).__name__,
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "is_trained": getattr(self.index, 'is_trained', True),
            "metric_type": getattr(self.index, 'metric_type', 'Inner Product')
        }
        
        # Add specific info for different index types
        if hasattr(self.index, 'nlist'):
            info["nlist"] = self.index.nlist
            info["nprobe"] = getattr(self.index, 'nprobe', 1)
        
        if hasattr(self.index, 'hnsw'):
            info["hnsw_M"] = self.index.hnsw.M
            info["hnsw_efSearch"] = self.index.hnsw.efSearch
            info["hnsw_efConstruction"] = getattr(self.index.hnsw, 'efConstruction', 'N/A')
        
        if hasattr(self.index, 'pq'):
            info["pq_m"] = self.index.pq.M
            info["pq_nbits"] = self.index.pq.nbits
        
        return info
    
    def optimize_search_params(self, query_embeddings: np.ndarray, 
                             ground_truth_indices: np.ndarray = None) -> Dict:
        """
        Optimize search parameters for the current index type.
        
        Args:
            query_embeddings: Sample query embeddings for testing
            ground_truth_indices: Optional ground truth for accuracy measurement
            
        Returns:
            Dictionary with optimal parameters and performance metrics
        """
        if self.index is None:
            raise ValueError("No index loaded")
        
        results = {}
        
        if hasattr(self.index, 'nprobe'):
            # Optimize IVF nprobe parameter
            nprobe_values = [1, 4, 8, 16, 32, 64, 128]
            best_nprobe = 1
            best_time = float('inf')
            
            print("🔧 Optimizing IVF nprobe parameter...")
            
            for nprobe in nprobe_values:
                if nprobe > self.index.nlist:
                    continue
                
                self.index.nprobe = nprobe
                
                start_time = time.time()
                for query in query_embeddings:
                    self.search(query, k=10)
                avg_time = (time.time() - start_time) / len(query_embeddings) * 1000
                
                if avg_time < best_time:
                    best_time = avg_time
                    best_nprobe = nprobe
                
                print(f"  nprobe={nprobe}: {avg_time:.2f}ms per query")
            
            self.index.nprobe = best_nprobe
            results['optimal_nprobe'] = best_nprobe
            results['optimal_time_ms'] = best_time
        
        elif hasattr(self.index, 'hnsw'):
            # Optimize HNSW efSearch parameter
            ef_values = [16, 32, 64, 128, 256, 512]
            best_ef = 64
            best_time = float('inf')
            
            print("🔧 Optimizing HNSW efSearch parameter...")
            
            for ef in ef_values:
                self.index.hnsw.efSearch = ef
                
                start_time = time.time()
                for query in query_embeddings:
                    self.search(query, k=10)
                avg_time = (time.time() - start_time) / len(query_embeddings) * 1000
                
                if avg_time < best_time:
                    best_time = avg_time
                    best_ef = ef
                
                print(f"  efSearch={ef}: {avg_time:.2f}ms per query")
            
            self.index.hnsw.efSearch = best_ef
            results['optimal_efSearch'] = best_ef
            results['optimal_time_ms'] = best_time
        
        return results
