"""
Document Chunker for BGE Large Embeddings
Handles document preprocessing and chunking optimized for BGE Large model.
"""

import re
from typing import List, Dict

class DocumentChunker:
    """Handles document chunking for BGE Large embeddings."""
    
    def __init__(self):
        pass
    
    def chunk_main_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Chunk the main document into sections optimized for BGE Large.
        
        Args:
            file_path: Path to the main document
            
        Returns:
            List of chunks with metadata
        """
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        chunks = []
        current_section = "Introduction"
        current_content = ""
        section_counter = 1
        
        lines = content.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
            
            # Check if this line is a header (short line ending with colon, not Q:)
            if len(line) < 100 and line.endswith(':') and not line.startswith('Q:'):
                # Save previous section if it has content
                if current_content.strip():
                    chunks.append({
                        'text': current_content.strip(),
                        'section': current_section,
                        'document_type': 'MAIN',
                        'chunk_id': len(chunks),
                        'word_count': len(current_content.split()),
                        'char_count': len(current_content)
                    })
                
                # Start new section
                current_section = f"Section_{section_counter}"
                section_counter += 1
                current_content = line + "\n"
            else:
                # Add to current section
                current_content += line + "\n"
        
        # Add the last section
        if current_content.strip():
            chunks.append({
                'text': current_content.strip(),
                'section': current_section,
                'document_type': 'MAIN',
                'chunk_id': len(chunks),
                'word_count': len(current_content.split()),
                'char_count': len(current_content)
            })
        
        print(f"✅ Main document chunked into {len(chunks)} sections")
        return chunks
    
    def chunk_faq_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Chunk the FAQ document into Q&A pairs optimized for BGE Large.
        
        Args:
            file_path: Path to the FAQ document
            
        Returns:
            List of Q&A chunks with metadata
        """
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        chunks = []
        lines = content.split('\n')
        current_qa = ""
        current_question = ""
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                if current_qa.strip():
                    # End of a Q&A pair
                    chunks.append({
                        'text': current_qa.strip(),
                        'section': 'FAQ',
                        'document_type': 'FAQ',
                        'chunk_id': len(chunks),
                        'question': current_question,
                        'word_count': len(current_qa.split()),
                        'char_count': len(current_qa)
                    })
                    current_qa = ""
                    current_question = ""
                continue
            
            # Extract question for metadata
            if line.startswith('Q:'):
                current_question = line[2:].strip()
            
            # Add line to current Q&A
            current_qa += line + "\n"
        
        # Add the last Q&A if exists
        if current_qa.strip():
            chunks.append({
                'text': current_qa.strip(),
                'section': 'FAQ',
                'document_type': 'FAQ',
                'chunk_id': len(chunks),
                'question': current_question,
                'word_count': len(current_qa.split()),
                'char_count': len(current_qa)
            })
        
        print(f"✅ FAQ document chunked into {len(chunks)} Q&A pairs")
        return chunks
    
    def chunk_with_overlap(self, text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
        """
        Chunk text with overlapping windows for better context preservation.
        Optimized for BGE Large's 512 token context window.
        
        Args:
            text: Text to chunk
            chunk_size: Target chunk size in characters
            overlap: Overlap size in characters
            
        Returns:
            List of overlapping text chunks
        """
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings within the last 100 characters
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + chunk_size - 100:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - overlap
            
            # Avoid infinite loop
            if start >= len(text):
                break
        
        return chunks
    
    def get_chunk_stats(self, chunks: List[Dict[str, str]]) -> Dict:
        """Get comprehensive statistics about the chunks."""
        if not chunks:
            return {}
        
        text_lengths = [chunk['char_count'] for chunk in chunks if 'char_count' in chunk]
        word_counts = [chunk['word_count'] for chunk in chunks if 'word_count' in chunk]
        
        # Fallback if char_count/word_count not available
        if not text_lengths:
            text_lengths = [len(chunk['text']) for chunk in chunks]
        if not word_counts:
            word_counts = [len(chunk['text'].split()) for chunk in chunks]
        
        document_types = list(set(chunk['document_type'] for chunk in chunks))
        sections = list(set(chunk['section'] for chunk in chunks))
        
        # Calculate token estimates (rough approximation: 1 token ≈ 4 characters)
        token_estimates = [length // 4 for length in text_lengths]
        
        stats = {
            'total_chunks': len(chunks),
            'avg_char_length': sum(text_lengths) / len(text_lengths) if text_lengths else 0,
            'max_char_length': max(text_lengths) if text_lengths else 0,
            'min_char_length': min(text_lengths) if text_lengths else 0,
            'avg_word_count': sum(word_counts) / len(word_counts) if word_counts else 0,
            'max_word_count': max(word_counts) if word_counts else 0,
            'min_word_count': min(word_counts) if word_counts else 0,
            'avg_token_estimate': sum(token_estimates) / len(token_estimates) if token_estimates else 0,
            'max_token_estimate': max(token_estimates) if token_estimates else 0,
            'document_types': document_types,
            'sections': sections,
            'chunks_by_type': {doc_type: sum(1 for chunk in chunks if chunk['document_type'] == doc_type) 
                             for doc_type in document_types}
        }
        
        return stats
    
    def optimize_chunks_for_bge_large(self, chunks: List[Dict[str, str]], 
                                    max_tokens: int = 400) -> List[Dict[str, str]]:
        """
        Optimize chunks for BGE Large model (512 token context limit).
        Split chunks that are too long and merge chunks that are too short.
        
        Args:
            chunks: List of chunks to optimize
            max_tokens: Maximum tokens per chunk (leaving buffer for instruction)
            
        Returns:
            Optimized list of chunks
        """
        optimized_chunks = []
        
        for chunk in chunks:
            text = chunk['text']
            estimated_tokens = len(text) // 4  # Rough estimate
            
            if estimated_tokens > max_tokens:
                # Split long chunks
                sub_chunks = self.chunk_with_overlap(text, chunk_size=max_tokens * 4, overlap=50)
                for i, sub_chunk in enumerate(sub_chunks):
                    new_chunk = chunk.copy()
                    new_chunk['text'] = sub_chunk
                    new_chunk['chunk_id'] = f"{chunk['chunk_id']}.{i}"
                    new_chunk['word_count'] = len(sub_chunk.split())
                    new_chunk['char_count'] = len(sub_chunk)
                    optimized_chunks.append(new_chunk)
            else:
                # Keep chunk as is
                optimized_chunks.append(chunk)
        
        print(f"✅ Optimized {len(chunks)} chunks to {len(optimized_chunks)} chunks for BGE Large")
        return optimized_chunks
