"""
BGE Large Embedding Generator
Handles BAAI/bge-large-en-v1.5 model for high-quality retrieval tasks.
Optimized for maximum accuracy with 1024-dimensional embeddings.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import normalize_embeddings
from typing import List
import time
import torch

class BGELargeEmbedder:
    """Generates embeddings using BAAI/bge-large-en-v1.5 model."""
    
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        self.model_name = model_name
        self.model = None
        self.dimensions = 1024  # BGE-large-en-v1.5 has 1024 dimensions
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"✅ BGE Large Embedder initialized with {model_name} ({self.dimensions} dimensions)")
        print(f"🎯 MTEB Score: 64.23 (highest among free models)")
        print(f"💻 Device: {self.device}")
    
    def load_model(self):
        """Load the BGE Large model with optimizations."""
        if self.model is None:
            print("🔄 Loading BGE Large model (this may take a moment)...")
            start_time = time.time()
            
            self.model = SentenceTransformer(self.model_name)
            self.model = self.model.to(self.device)
            
            load_time = time.time() - start_time
            print(f"✅ BGE Large model loaded successfully in {load_time:.2f} seconds")
            print(f"📊 Model parameters: ~335M")
            print(f"🧠 Memory usage: ~1.3GB")
    
    def get_embedding(self, text: str, add_instruction: bool = True) -> np.ndarray:
        """Get embedding for a single text with optional instruction prefix."""
        if self.model is None:
            self.load_model()
        
        # Add instruction prefix for better retrieval performance
        if add_instruction:
            instruction = "Represent this sentence for searching relevant passages: "
            text_with_instruction = instruction + text
        else:
            text_with_instruction = text
        
        embedding = self.model.encode(
            text_with_instruction, 
            convert_to_tensor=True,
            device=self.device
        )
        
        # Convert to numpy and normalize
        embedding_np = embedding.cpu().numpy()
        return normalize_embeddings(embedding_np.reshape(1, -1))[0]
    
    def get_embeddings_batch(self, texts: List[str], batch_size: int = 16, 
                           add_instruction: bool = True, instruction_type: str = "passage") -> np.ndarray:
        """
        Get embeddings for multiple texts with optimized batching.
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing (optimized for BGE Large)
            add_instruction: Whether to add instruction prefix
            instruction_type: Type of instruction ("passage" or "query")
        """
        if self.model is None:
            self.load_model()
        
        print(f"🔄 Generating embeddings for {len(texts)} texts using {self.model_name}...")
        print(f"📊 Dimensions: {self.dimensions}, Batch size: {batch_size}")
        
        # Add instruction prefix based on type
        if add_instruction:
            if instruction_type == "query":
                instruction = "Represent this question for searching relevant passages: "
            else:  # passage
                instruction = "Represent this passage for searching relevant passages: "
            
            texts_with_instruction = [instruction + text for text in texts]
        else:
            texts_with_instruction = texts
        
        start_time = time.time()
        
        embeddings = self.model.encode(
            texts_with_instruction,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            device=self.device,
            normalize_embeddings=True  # Built-in normalization
        )
        
        # Convert to numpy
        embeddings_np = embeddings.cpu().numpy()
        
        processing_time = time.time() - start_time
        texts_per_second = len(texts) / processing_time
        
        print(f"✅ Generated {len(embeddings_np)} embeddings")
        print(f"⚡ Processing time: {processing_time:.2f} seconds")
        print(f"🚀 Speed: {texts_per_second:.1f} texts/second")
        print(f"💾 Memory usage: {embeddings_np.nbytes / 1024 / 1024:.2f} MB")
        
        return embeddings_np
    
    def get_query_embedding(self, query: str) -> np.ndarray:
        """Get embedding specifically optimized for query text."""
        return self.get_embedding(query, add_instruction=True)
    
    def get_passage_embeddings(self, passages: List[str], batch_size: int = 16) -> np.ndarray:
        """Get embeddings specifically optimized for passage text."""
        return self.get_embeddings_batch(
            passages, 
            batch_size=batch_size, 
            add_instruction=True, 
            instruction_type="passage"
        )
    
    def get_embedding_dimensions(self) -> int:
        """Get the dimension size of the embedding model."""
        return self.dimensions
    
    def normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length for better similarity search."""
        return normalize_embeddings(embeddings)
    
    def benchmark_performance(self, test_texts: List[str] = None) -> dict:
        """Benchmark the model performance with different batch sizes."""
        if self.model is None:
            self.load_model()
        
        if test_texts is None:
            test_texts = [
                "What is machine learning and how does it work?",
                "Explain the concept of artificial intelligence in simple terms.",
                "How do neural networks process information?",
                "What are the applications of deep learning?",
                "Describe the difference between supervised and unsupervised learning."
            ] * 10  # 50 texts total
        
        batch_sizes = [1, 4, 8, 16, 32]
        results = {}
        
        print("🧪 Benchmarking BGE Large performance...")
        print("=" * 50)
        
        for batch_size in batch_sizes:
            start_time = time.time()
            embeddings = self.model.encode(
                test_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_tensor=True,
                device=self.device
            )
            end_time = time.time()
            
            total_time = end_time - start_time
            time_per_text = total_time / len(test_texts)
            texts_per_second = len(test_texts) / total_time
            
            results[batch_size] = {
                'total_time': total_time,
                'time_per_text': time_per_text,
                'texts_per_second': texts_per_second
            }
            
            print(f"Batch size {batch_size:2d}: {total_time:.2f}s total, "
                  f"{time_per_text:.4f}s per text, {texts_per_second:.1f} texts/s")
        
        # Find optimal batch size
        optimal_batch = max(results.keys(), key=lambda k: results[k]['texts_per_second'])
        print(f"\n🎯 Optimal batch size: {optimal_batch}")
        print(f"📊 Peak performance: {results[optimal_batch]['texts_per_second']:.1f} texts/second")
        
        return results
    
    def get_model_info(self) -> dict:
        """Get comprehensive information about the model."""
        return {
            'model_name': self.model_name,
            'dimensions': self.dimensions,
            'mteb_score': 64.23,
            'context_length': 512,
            'model_size': '~335M parameters',
            'memory_usage': '~1.3GB',
            'device': self.device,
            'performance': {
                'retrieval_score': 54.29,
                'clustering_score': 46.08,
                'pair_classification': 87.12,
                'overall_mteb': 64.23
            },
            'advantages': [
                'Highest MTEB score among free models',
                'Excellent retrieval performance',
                'Optimized for semantic search',
                'Instruction-aware embeddings',
                'Strong clustering capabilities'
            ],
            'best_for': [
                'High-quality semantic search',
                'Production RAG systems',
                'Complex question answering',
                'Document retrieval',
                'Research applications'
            ]
        }

# Convenience functions for different use cases
def create_retrieval_embedder() -> BGELargeEmbedder:
    """Create embedder optimized for retrieval tasks."""
    return BGELargeEmbedder()

def create_high_accuracy_embedder() -> BGELargeEmbedder:
    """Create embedder for maximum accuracy applications."""
    return BGELargeEmbedder()

def benchmark_bge_large():
    """Quick benchmark of BGE Large model."""
    embedder = BGELargeEmbedder()
    return embedder.benchmark_performance()
