"""
BGE Large HNSW FAISS Document Search
Search interface for the BGE Large-powered HNSW FAISS index.
Optimized for ultra-fast approximate search with highest quality retrieval among free models.
"""

import os
import sys
import time
from typing import List, Dict

# Add src to path
src_path = os.path.join(os.path.dirname(__file__), 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# Import after adding to path
from bge_large_embedder import BGELargeEmbedder
from faiss_indexer import FAISSIndexer

class BGELargeDocumentSearch:
    """Search interface for BGE Large-powered HNSW FAISS index with ultra-fast approximate search."""
    
    def __init__(self):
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
        
        # Initialize embedder (model will be loaded on first use)
        print("🔄 Initializing BGE Large embedder...")
        self.embedder = BGELargeEmbedder()
        
        # Initialize indexer
        self.indexer = FAISSIndexer(embedding_dim=1024)
        
        # Load index and metadata
        self.metadata = self.indexer.load_index('models/index.faiss', 'models/metadata.pkl')
        
        self.is_loaded = True
        print("✅ BGE Large HNSW FAISS search system loaded and ready!")
        print("🏆 Using highest quality free embedding model (MTEB: 64.23)")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for relevant documents with BGE Large quality."""
        if not self.is_loaded:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Generate query embedding with instruction prefix
        query_embedding = self.embedder.get_query_embedding(query)
        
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
                    'chunk_id': chunk.get('chunk_id', 0),
                    'question': chunk.get('question', ''),
                    'word_count': chunk.get('word_count', 0),
                    'char_count': chunk.get('char_count', 0)
                })
        
        return results
    
    def search_with_timing(self, query: str, k: int = 5) -> Dict:
        """Search with comprehensive timing and quality metrics."""
        start_time = time.time()
        
        # Generate query embedding with instruction prefix
        query_embedding = self.embedder.get_query_embedding(query)
        embedding_time = time.time() - start_time
        
        # Search the index with timing
        search_start = time.time()
        search_result = self.indexer.search_with_timing(query_embedding, k)
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(search_result['scores'], search_result['indices'])):
            if idx < len(self.metadata):  # Valid index
                chunk = self.metadata[idx]
                results.append({
                    'rank': i + 1,
                    'score': float(score),
                    'text': chunk['text'],
                    'section': chunk['section'],
                    'document_type': chunk.get('document_type', 'unknown'),
                    'chunk_id': chunk.get('chunk_id', 0),
                    'question': chunk.get('question', ''),
                    'word_count': chunk.get('word_count', 0),
                    'char_count': chunk.get('char_count', 0)
                })
        
        # Total time from query to results
        total_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        return {
            'query': query,
            'results': results,
            'search_time_ms': total_time,
            'embedding_time_ms': embedding_time * 1000,
            'index_search_time_ms': search_result['search_time_ms'],
            'total_results': len(results),
            'model_info': {
                'model': 'BAAI/bge-large-en-v1.5',
                'dimensions': 1024,
                'mteb_score': 64.23,
                'quality': 'Highest among free models',
                'parameters': '~335M'
            }
        }
    
    def advanced_search(self, query: str, k: int = 10, rerank_k: int = 5, 
                       filter_type: str = None) -> List[Dict]:
        """
        Advanced search with filtering and reranking capabilities.
        
        Args:
            query: Search query
            k: Initial number of candidates to retrieve
            rerank_k: Final number of results after reranking
            filter_type: Filter by document type ('MAIN', 'FAQ', or None)
        """
        if not self.is_loaded:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Get initial results
        initial_results = self.search(query, k=k)
        
        # Apply filtering if specified
        if filter_type:
            initial_results = [r for r in initial_results if r['document_type'] == filter_type]
        
        # Simple reranking based on text length and score combination
        for result in initial_results:
            # Boost score for longer, more detailed chunks
            length_bonus = min(0.1, result['word_count'] / 1000)  # Max 0.1 bonus
            result['rerank_score'] = result['score'] + length_bonus
        
        # Sort by reranked score and return top results
        reranked_results = sorted(initial_results, key=lambda x: x['rerank_score'], reverse=True)
        return reranked_results[:rerank_k]
    
    def get_similar_chunks(self, chunk_id: str, k: int = 5) -> List[Dict]:
        """Find chunks similar to a given chunk."""
        if not self.is_loaded:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Find the chunk by ID
        target_chunk = None
        for chunk in self.metadata:
            if str(chunk.get('chunk_id', '')) == str(chunk_id):
                target_chunk = chunk
                break
        
        if not target_chunk:
            raise ValueError(f"Chunk with ID {chunk_id} not found")
        
        # Use the chunk text as query
        return self.search(target_chunk['text'], k=k+1)[1:]  # Exclude the chunk itself

def main():
    """Test the BGE Large HNSW document search system."""
    print(f"\n{'='*60}")
    print(f"TESTING BGE LARGE HNSW FAISS SEARCH SYSTEM")
    print(f"{'='*60}")
    print("🏆 Highest quality free embedding model")
    print("📊 MTEB Score: 64.23")
    print("🎯 Optimized for retrieval excellence")
    
    try:
        search_system = BGELargeDocumentSearch()
        search_system.load_index()
        
        # Test searches with various complexity levels
        queries = [
            "What services does IndiVillage offer?",
            "Who is the CEO and founder?",
            "What awards and recognition has the company received?",
            "How can I contact IndiVillage for business inquiries?",
            "What makes IndiVillage unique in the tech industry?",
            "Tell me about the company's social impact initiatives",
            "What are the main technology capabilities?",
            "How does IndiVillage ensure data quality?"
        ]
        
        print(f"\n🔍 Testing {len(queries)} queries...")
        print("-" * 60)
        
        total_time = 0
        all_scores = []
        
        for i, query in enumerate(queries, 1):
            print(f"\n{i}. Query: {query}")
            print("-" * 50)
            
            search_result = search_system.search_with_timing(query, k=3)
            total_time += search_result['search_time_ms']
            
            print(f"⚡ Total Time: {search_result['search_time_ms']:.2f} ms")
            print(f"   - Embedding: {search_result['embedding_time_ms']:.2f} ms")
            print(f"   - Index Search: {search_result['index_search_time_ms']:.2f} ms")
            print(f"🤖 Model: {search_result['model_info']['model']}")
            print(f"🏆 MTEB Score: {search_result['model_info']['mteb_score']}")
            print(f"📊 Results: {search_result['total_results']}")
            
            for result in search_result['results']:
                doc_type = result.get('document_type', 'unknown')
                score = result['score']
                all_scores.append(score)
                
                print(f"\n  Rank {result['rank']}: Score {score:.4f}")
                print(f"  📄 Type: {doc_type.upper()}")
                print(f"  📁 Section: {result['section']}")
                print(f"  📝 Words: {result.get('word_count', 0)}")
                if result.get('question'):
                    print(f"  ❓ Question: {result['question']}")
                print(f"  📖 Content: {result['text'][:200]}...")
        
        # Performance summary
        avg_time = total_time / len(queries)
        avg_score = sum(all_scores) / len(all_scores) if all_scores else 0
        
        print(f"\n{'='*60}")
        print(f"📊 PERFORMANCE SUMMARY")
        print(f"{'='*60}")
        print(f"Total queries: {len(queries)}")
        print(f"Total time: {total_time:.2f} ms")
        print(f"Average time: {avg_time:.2f} ms per query")
        print(f"Average score: {avg_score:.4f}")
        print(f"Model: BAAI/bge-large-en-v1.5")
        print(f"Quality: Highest among free models (MTEB: 64.23)")
        print(f"Dimensions: 1024")
        print(f"Parameters: ~335M")
        
        # Test advanced search
        print(f"\n🔬 Testing Advanced Search Features...")
        print("-" * 40)
        
        # Test filtering
        faq_results = search_system.advanced_search(
            "What services does IndiVillage offer?", 
            k=10, 
            rerank_k=3, 
            filter_type="FAQ"
        )
        print(f"FAQ-only results: {len(faq_results)}")
        
        main_results = search_system.advanced_search(
            "What services does IndiVillage offer?", 
            k=10, 
            rerank_k=3, 
            filter_type="MAIN"
        )
        print(f"Main document results: {len(main_results)}")
        
        print(f"\n✅ BGE Large HNSW search system testing complete!")
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Please run 'python build_index.py' first.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
