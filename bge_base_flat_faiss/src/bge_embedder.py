"""
BGE Embedding Generator
Handles BGE model loading and embedding generation using BAAI/bge-base-en-v1.5.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
import time

class BGEEmbedder:
    """Generates embeddings using BAAI/bge-base-en-v1.5 model."""
    
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        self.model_name = model_name
        self.model = None
        self.dimensions = 768  # BGE-base-en-v1.5 has 768 dimensions
        
        print(f"✅ BGE Embedder initialized with {model_name} ({self.dimensions} dimensions)")
    
    def load_model(self):
        """Load the BGE model."""
        if self.model is None:
            print("Loading BGE model...")
            self.model = SentenceTransformer(self.model_name)
            print("✅ BGE model loaded successfully")
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text."""
        if self.model is None:
            self.load_model()
        
        # BGE models work better with instruction prefix for retrieval tasks
        instruction = "Represent this sentence for searching relevant passages: "
        text_with_instruction = instruction + text
        
        embedding = self.model.encode(text_with_instruction, convert_to_tensor=True)
        return embedding.cpu().numpy()
    
    def get_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Get embeddings for multiple texts with batching."""
        if self.model is None:
            self.load_model()
        
        print(f"Generating embeddings for {len(texts)} texts...")
        
        # Add instruction prefix for better retrieval performance
        instruction = "Represent this sentence for searching relevant passages: "
        texts_with_instruction = [instruction + text for text in texts]
        
        embeddings = self.model.encode(
            texts_with_instruction, 
            convert_to_tensor=True,
            batch_size=batch_size,
            show_progress_bar=True
        )
        
        return embeddings.cpu().numpy()
    
    def normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length for better similarity search."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms
    
    def get_embedding_dimensions(self) -> int:
        """Get the dimension size of the embedding model."""
        return self.dimensions
