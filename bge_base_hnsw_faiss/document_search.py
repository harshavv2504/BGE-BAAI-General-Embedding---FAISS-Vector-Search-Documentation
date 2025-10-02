"""
BGE Base HNSW FAISS Document Search
Search interface for the BGE-powered HNSW FAISS index with ultra-fast approximate search.
"""

import os
import sys
import time
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from bge_embedder import BGEEmbedder
from faiss_indexer import FAISSIndexer

class BGEDocumentSearch:
    """Search interface for BGE-powered HNSW FAISS index with ultra-fast approximate search."""
    
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        self.model_name = model_name
        self.embedder = None
        self.indexer = None
        self.metadata = None
        self.is_loaded = False
    
    def load_index(self):
        """Load the pre-built index and metadata."""
        if not os.path.exists('models/index.faiss'):
            raise FileNotFoundError("Index not found. Please run 'python build_index.py' first.")
        
        if not os.path.exists('models/metadata.pkl'):
            raise FileNotFoundError("Metadata not found. Please run 'python build_index.py' first.")
        
        # Initialize embedder
        print("🔄 Loading BGE model...")
        self.embedder = BGEEmbedder(self.model_name)
        
        # Pre-load the model by generating a test embedding
        _ = self.embedder.get_embedding("test")
        print("✅ BGE model loaded and ready!")
        
        # Initialize indexer
        self.indexer = FAISSIndexer(self.embedder.get_embedding_dimensions())
        
        # Load index and metadata
        self.metadata = self.indexer.load_index('models/index.faiss', 'models/metadata.pkl')
        
        self.is_loaded = True
        print("✅ BGE HNSW FAISS search system loaded and ready!")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for relevant documents."""
        if not self.is_loaded:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Generate query embedding
        query_embedding = self.embedder.get_embedding(query)
        
        # Search the index
        scores, indices = self.indexer.search(query_embedding, k)
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores, indices)):
            if idx < len(self.metadata):  # Valid index
                chunk = self.metadata[idx]
                results.append({
                    'rank': i + 1,
                    'score': float(score),
                    'text': chunk['text'],
                    'section': chunk['section'],
                    'document_type': chunk.get('document_type', 'unknown'),
                    'chunk_id': chunk.get('chunk_id', 0)
                })
        
        return results
    
    def search_with_timing(self, query: str, k: int = 5) -> Dict:
        """Search with timing - from query to results."""
        start_time = time.time()
        
        # Generate query embedding
        query_embedding = self.embedder.get_embedding(query)
        
        # Search the index
        scores, indices = self.indexer.search(query_embedding, k)
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores, indices)):
            if idx < len(self.metadata):  # Valid index
                chunk = self.metadata[idx]
                results.append({
                    'rank': i + 1,
                    'score': float(score),
                    'text': chunk['text'],
                    'section': chunk['section'],
                    'document_type': chunk.get('document_type', 'unknown'),
                    'chunk_id': chunk.get('chunk_id', 0)
                })
        
        # Total time from query to results
        total_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        return {
            'query': query,
            'results': results,
            'search_time_ms': total_time,
            'total_results': len(results)
        }

def main():
    """Test the document search system."""
    search_system = BGEDocumentSearch()
    
    # Load existing index
    search_system.load_index()
    
    # Test searches
    queries = [
        "What services does IndiVillage offer?",
        "Who is the CEO?",
        "What awards has the company won?",
        "How do I contact IndiVillage?",
        "What makes IndiVillage stand out?"
    ]
    
    print("\n" + "="*60)
    print("BGE HNSW FAISS SEARCH RESULTS")
    print("="*60)
    
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 40)
        
        search_result = search_system.search_with_timing(query, k=3)
        
        print(f"Search Time: {search_result['search_time_ms']:.2f} ms")
        
        for result in search_result['results']:
            doc_type = result.get('document_type', 'unknown')
            print(f"Rank {result['rank']}: Score {result['score']:.4f}")
            print(f"Document Type: {doc_type.upper()}")
            print(f"Section: {result['section']}")
            print(f"Text: {result['text'][:200]}...")
            print()

if __name__ == "__main__":
    main()
