"""
BGE Large HNSW FAISS Interactive Chatbot
Interactive chatbot interface for BGE Large-powered HNSW FAISS document search.
Highest quality free embedding model with ultra-fast approximate search.
"""

import os
import sys
from typing import Dict

# Add src to path
src_path = os.path.join(os.path.dirname(__file__), 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from document_search import BGELargeDocumentSearch

class BGELargeChatbot:
    """Interactive chatbot for BGE Large HNSW FAISS search with ultra-fast approximate search."""
    
    def __init__(self):
        self.search_system = BGELargeDocumentSearch()
        self.is_ready = False
    
    def initialize(self) -> bool:
        """Initialize the chatbot by loading the index."""
        try:
            self.search_system.load_index()
            self.is_ready = True
            print("🚀 BGE Large HNSW FAISS Chatbot ready!")
            print("🏆 Using highest quality free embedding model")
            print("📊 MTEB Score: 64.23 | Dimensions: 1024 | Parameters: ~335M")
            return True
        except Exception as e:
            print(f"❌ Failed to initialize chatbot: {e}")
            return False
    
    def search(self, query: str) -> Dict:
        """Search for relevant content."""
        if not self.is_ready:
            return {"error": "Chatbot not initialized"}
        
        return self.search_system.search_with_timing(query, k=3)
    
    def advanced_search(self, query: str, filter_type: str = None) -> Dict:
        """Perform advanced search with filtering."""
        if not self.is_ready:
            return {"error": "Chatbot not initialized"}
        
        try:
            results = self.search_system.advanced_search(
                query, k=10, rerank_k=3, filter_type=filter_type
            )
            return {
                'query': query,
                'results': results,
                'total_results': len(results),
                'filter_applied': filter_type
            }
        except Exception as e:
            return {"error": str(e)}
    
    def format_response(self, search_result: Dict) -> str:
        """Format search results for display."""
        if 'error' in search_result:
            return f"❌ {search_result['error']}"
        
        model_info = search_result.get('model_info', {})
        response = f"🔍 **Query:** {search_result['query']}\n"
        response += f"⚡ **Search Time:** {search_result.get('search_time_ms', 0):.2f} ms\n"
        
        if 'embedding_time_ms' in search_result:
            response += f"   - Embedding: {search_result['embedding_time_ms']:.2f} ms\n"
            response += f"   - Index Search: {search_result['index_search_time_ms']:.2f} ms\n"
        
        response += f"🤖 **Model:** {model_info.get('model', 'BGE Large')}\n"
        response += f"🏆 **MTEB Score:** {model_info.get('mteb_score', 64.23)}\n"
        response += f"📊 **Found:** {search_result['total_results']} results\n"
        
        if search_result.get('filter_applied'):
            response += f"🔽 **Filter:** {search_result['filter_applied']} documents only\n"
        
        response += "\n"
        
        for result in search_result['results']:
            doc_type = result.get('document_type', 'unknown')
            response += f"**{result['rank']}. Score: {result['score']:.4f}**\n"
            response += f"📄 Document Type: {doc_type.upper()}\n"
            response += f"📁 Section: {result['section']}\n"
            
            if result.get('question'):
                response += f"❓ Question: {result['question']}\n"
            
            response += f"📝 Words: {result.get('word_count', 0)} | "
            response += f"Characters: {result.get('char_count', 0)}\n"
            response += f"📖 **Full Content:**\n{result['text']}\n"
            response += "=" * 80 + "\n\n"
        
        return response
    
    def run(self):
        """Run the interactive chatbot."""
        if not self.initialize():
            return
        
        print("\n" + "=" * 70)
        print("🤖 BGE LARGE HNSW FAISS CHATBOT")
        print("=" * 70)
        print("🏆 Highest Quality Free Embedding Model (MTEB: 64.23)")
        print("📊 1024 Dimensions | ~335M Parameters")
        print("🎯 Optimized for Retrieval Excellence")
        print("=" * 70)
        print("Commands:")
        print("  'help' - Show commands")
        print("  'info' - Model information")
        print("  'faq' - Search FAQ only")
        print("  'main' - Search main document only")
        print("  'benchmark' - Run performance test")
        print("  'quit' - Exit chatbot")
        print("=" * 70)
        
        while True:
            try:
                query = input("\n❓ Your question: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("👋 Exiting BGE Large HNSW chatbot. Goodbye!")
                    break
                
                if query.lower() == 'help':
                    self.show_help()
                    continue
                
                if query.lower() == 'info':
                    self.show_model_info()
                    continue
                
                if query.lower() == 'benchmark':
                    self.run_benchmark()
                    continue
                
                # Handle filtered searches
                filter_type = None
                if query.lower().startswith('faq '):
                    filter_type = 'FAQ'
                    query = query[4:].strip()
                elif query.lower().startswith('main '):
                    filter_type = 'MAIN'
                    query = query[5:].strip()
                
                print("\n🔍 Searching with BGE Large...")
                
                if filter_type:
                    search_result = self.advanced_search(query, filter_type)
                else:
                    search_result = self.search(query)
                
                response = self.format_response(search_result)
                print(response)
                
            except KeyboardInterrupt:
                print("\n👋 Exiting BGE Large HNSW chatbot. Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def show_help(self):
        """Show help information."""
        help_text = """
🆘 **BGE LARGE HNSW CHATBOT COMMANDS:**

**Basic Search:**
- Type any question to search all documents
- Questions are processed with instruction prefixes for optimal retrieval

**Filtered Search:**
- 'faq [question]' - Search FAQ documents only
- 'main [question]' - Search main document only

**System Commands:**
- 'help' - Show this help message
- 'info' - Show detailed model information
- 'benchmark' - Run performance benchmark
- 'quit' or 'exit' - Exit the chatbot

**Search Tips:**
- Ask specific questions for better results
- Try different phrasings if needed
- BGE Large excels at complex, detailed queries
- The model uses instruction-aware embeddings for better accuracy

**Model Features:**
- 🏆 Highest MTEB score among free models (64.23)
- 📊 1024-dimensional embeddings
- 🎯 Optimized for retrieval tasks
- 🧠 ~335M parameters for high quality
- ⚡ Instruction-aware embeddings
        """
        print(help_text)
    
    def show_model_info(self):
        """Show detailed model information."""
        if hasattr(self.search_system, 'embedder') and self.search_system.embedder:
            info = self.search_system.embedder.get_model_info()
            print(f"\n🤖 **BGE LARGE MODEL INFORMATION:**")
            print(f"Model: {info['model_name']}")
            print(f"Dimensions: {info['dimensions']}")
            print(f"MTEB Score: {info['mteb_score']} (highest among free models)")
            print(f"Context Length: {info['context_length']} tokens")
            print(f"Model Size: {info['model_size']}")
            print(f"Memory Usage: {info['memory_usage']}")
            print(f"Device: {info['device']}")
            
            print(f"\n📊 **PERFORMANCE BREAKDOWN:**")
            perf = info['performance']
            print(f"Retrieval Score: {perf['retrieval_score']}")
            print(f"Clustering Score: {perf['clustering_score']}")
            print(f"Pair Classification: {perf['pair_classification']}")
            print(f"Overall MTEB: {perf['overall_mteb']}")
            
            print(f"\n✨ **KEY ADVANTAGES:**")
            for advantage in info['advantages']:
                print(f"  • {advantage}")
            
            print(f"\n🎯 **BEST FOR:**")
            for use_case in info['best_for']:
                print(f"  • {use_case}")
        else:
            print("❌ Model information not available. Please initialize the system first.")
    
    def run_benchmark(self):
        """Run a quick performance benchmark."""
        if not self.is_ready:
            print("❌ System not ready. Please initialize first.")
            return
        
        print("\n🧪 Running BGE Large Performance Benchmark...")
        print("-" * 50)
        
        test_queries = [
            "What services does IndiVillage offer?",
            "Who founded the company?",
            "What are the main technology capabilities?",
            "How can I contact IndiVillage?",
            "What makes the company unique?"
        ]
        
        total_time = 0
        scores = []
        
        for i, query in enumerate(test_queries, 1):
            result = self.search(query)
            if 'search_time_ms' in result:
                total_time += result['search_time_ms']
                if result['results']:
                    scores.append(result['results'][0]['score'])
            
            print(f"{i}. '{query}' - {result.get('search_time_ms', 0):.2f}ms")
        
        avg_time = total_time / len(test_queries)
        avg_score = sum(scores) / len(scores) if scores else 0
        
        print(f"\n📊 **BENCHMARK RESULTS:**")
        print(f"Average search time: {avg_time:.2f} ms")
        print(f"Average top score: {avg_score:.4f}")
        print(f"Total queries: {len(test_queries)}")
        print(f"Model: BAAI/bge-large-en-v1.5")
        print(f"Quality: Highest among free models")

def main():
    """Main function to run the BGE Large HNSW chatbot."""
    chatbot = BGELargeChatbot()
    chatbot.run()

if __name__ == "__main__":
    main()
