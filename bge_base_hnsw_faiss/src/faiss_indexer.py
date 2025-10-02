"""
FAISS Index Builder for BGE Embeddings
Creates and manages FAISS indexes with BGE embeddings.
"""

import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple

class FAISSIndexer:
    """Handles FAISS index creation and management for BGE embeddings."""
    
    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        self.index = None
    
    def create_index(self, index_type: str = "flat") -> faiss.Index:
        """Create a FAISS index based on the specified type."""
        if index_type == "flat":
            # Flat index for exact search (best for small to medium datasets)
            self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product for normalized embeddings
        elif index_type == "ivf":
            # IVF index for approximate search (good for large datasets)
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, 100)  # 100 clusters
        elif index_type == "hnsw":
            # HNSW index for fast approximate search
            self.index = faiss.IndexHNSWFlat(self.embedding_dim, 32)  # 32 connections per node
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        print(f"✅ Created FAISS {index_type} index with {self.embedding_dim} dimensions")
        return self.index
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict] = None):
        """Add embeddings to the index."""
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first.")
        
        # Normalize embeddings for Inner Product similarity
        embeddings_normalized = self._normalize_embeddings(embeddings)
        
        # Train index if needed (for IVF)
        if hasattr(self.index, 'is_trained') and not self.index.is_trained:
            print("Training IVF index...")
            self.index.train(embeddings_normalized)
        
        # Add embeddings to index
        self.index.add(embeddings_normalized)
        
        print(f"✅ Added {len(embeddings)} embeddings to index")
        print(f"📊 Total vectors in index: {self.index.ntotal}")
        
        return self.index
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar embeddings."""
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first.")
        
        # Normalize query embedding
        query_normalized = self._normalize_embeddings(query_embedding.reshape(1, -1))
        
        # Search
        scores, indices = self.index.search(query_normalized, k)
        
        return scores[0], indices[0]
    
    def save_index(self, index_path: str, metadata_path: str, metadata: List[Dict]):
        """Save the index and metadata to disk."""
        if not os.path.exists('models'):
            os.makedirs('models')
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"✅ Index saved to {index_path}")
        print(f"✅ Metadata saved to {metadata_path}")
    
    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load the index and metadata from disk."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        print(f"✅ Index loaded from {index_path}")
        print(f"✅ Metadata loaded from {metadata_path}")
        print(f"📊 Index contains {self.index.ntotal} vectors")
        
        return metadata
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms
