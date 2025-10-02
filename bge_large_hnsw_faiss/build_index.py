"""
Build FAISS Index for BGE Large Embeddings
Creates and saves a searchable index using BAAI/bge-large-en-v1.5.
Optimized for high-quality retrieval with 1024-dimensional embeddings.
"""

import os
import sys
from typing import List, Dict

# Add src to path
src_path = os.path.join(os.path.dirname(__file__), 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from bge_large_embedder import BGELargeEmbedder
from document_chunker import DocumentChunker
from faiss_indexer import FAISSIndexer

def build_and_save_index(
    main_doc_path: str = "data/IndiVillage_Tech_Solutions_Overview.txt",
    faq_doc_path: str = "data/faq.txt",
    index_type: str = "flat",
    optimize_chunks: bool = True
) -> None:
    """
    Build and save FAISS index with BGE Large embeddings.
    
    Args:
        main_doc_path: Path to main document
        faq_doc_path: Path to FAQ document
        index_type: FAISS index type ("flat", "ivf", "hnsw", "pq")
        optimize_chunks: Whether to optimize chunks for BGE Large
    """
    print("🚀 Building FAISS Index with BAAI/bge-large-en-v1.5")
    print("=" * 60)
    print("🎯 MTEB Score: 64.23 (highest among free models)")
    print("📊 Dimensions: 1024")
    print("🧠 Model Size: ~335M parameters")
    
    # Initialize components
    print(f"\n🔧 Initializing components...")
    embedder = BGELargeEmbedder()
    chunker = DocumentChunker()
    indexer = FAISSIndexer(embedding_dim=1024)
    
    # Process documents
    print(f"\n📄 Processing documents...")
    
    # Chunk main document
    if os.path.exists(main_doc_path):
        main_chunks = chunker.chunk_main_document(main_doc_path)
    else:
        print(f"⚠️ Main document not found: {main_doc_path}")
        main_chunks = []
    
    # Chunk FAQ document
    if os.path.exists(faq_doc_path):
        faq_chunks = chunker.chunk_faq_document(faq_doc_path)
    else:
        print(f"⚠️ FAQ document not found: {faq_doc_path}")
        faq_chunks = []
    
    # Combine all chunks
    all_chunks = main_chunks + faq_chunks
    
    if not all_chunks:
        raise ValueError("No chunks found. Please check your document paths.")
    
    print(f"📊 Total chunks: {len(all_chunks)}")
    print(f"   - Main document: {len(main_chunks)} chunks")
    print(f"   - FAQ document: {len(faq_chunks)} chunks")
    
    # Optimize chunks for BGE Large if requested
    if optimize_chunks:
        print(f"\n🔧 Optimizing chunks for BGE Large...")
        all_chunks = chunker.optimize_chunks_for_bge_large(all_chunks)
    
    # Get chunk statistics
    stats = chunker.get_chunk_stats(all_chunks)
    print(f"\n📈 Chunk Statistics:")
    print(f"   - Total chunks: {stats['total_chunks']}")
    print(f"   - Average length: {stats['avg_char_length']:.0f} characters")
    print(f"   - Average words: {stats['avg_word_count']:.0f} words")
    print(f"   - Average tokens (est.): {stats['avg_token_estimate']:.0f}")
    print(f"   - Max tokens (est.): {stats['max_token_estimate']:.0f}")
    print(f"   - Document types: {', '.join(stats['document_types'])}")
    
    # Check if any chunks exceed BGE Large context limit
    if stats['max_token_estimate'] > 400:
        print(f"⚠️ Some chunks may exceed BGE Large optimal context length")
        print(f"   Consider using optimize_chunks=True or manual chunk splitting")
    
    # Generate embeddings
    print(f"\n🔄 Generating 1024D embeddings with BGE Large...")
    texts = [chunk['text'] for chunk in all_chunks]
    
    # Use optimized batch size for BGE Large
    optimal_batch_size = 16  # Balanced for BGE Large
    embeddings = embedder.get_passage_embeddings(texts, batch_size=optimal_batch_size)
    
    print(f"✅ Generated {len(embeddings)} embeddings")
    print(f"📊 Embedding shape: {embeddings.shape}")
    print(f"💾 Memory usage: {embeddings.nbytes / 1024 / 1024:.2f} MB")
    
    # Verify embeddings are normalized
    import numpy as np
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"🔍 Embedding norms: min={norms.min():.4f}, max={norms.max():.4f}, avg={norms.mean():.4f}")
    
    # Build index
    print(f"\n🏗️ Building {index_type.upper()} index...")
    indexer.build_index(embeddings, all_chunks, index_type=index_type)
    
    # Save index
    print(f"\n💾 Saving index and metadata...")
    indexer.save_index('models/index.faiss', 'models/metadata.pkl')
    
    # Display index info
    info = indexer.get_index_info()
    print(f"\n📊 Index Information:")
    for key, value in info.items():
        print(f"   - {key}: {value}")
    
    # Performance summary
    print(f"\n✅ Index building complete!")
    print(f"🎯 Ready for high-quality search with BGE Large")
    print(f"🏆 Model: BAAI/bge-large-en-v1.5 (MTEB: 64.23)")
    print(f"📊 Index type: {index_type.upper()}")
    print(f"🔍 Search quality: Excellent (highest among free models)")

def main():
    """Main function with configuration options."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Build FAISS index with BGE Large embeddings')
    parser.add_argument('--index-type', choices=['flat', 'ivf', 'hnsw', 'pq'], 
                       default='hnsw', help='FAISS index type')
    parser.add_argument('--main-doc', default='data/IndiVillage_Tech_Solutions_Overview.txt',
                       help='Path to main document')
    parser.add_argument('--faq-doc', default='data/faq.txt',
                       help='Path to FAQ document')
    parser.add_argument('--no-optimize', action='store_true',
                       help='Skip chunk optimization for BGE Large')
    
    args = parser.parse_args()
    
    try:
        build_and_save_index(
            main_doc_path=args.main_doc,
            faq_doc_path=args.faq_doc,
            index_type=args.index_type,
            optimize_chunks=not args.no_optimize
        )
    except Exception as e:
        print(f"❌ Error building index: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
