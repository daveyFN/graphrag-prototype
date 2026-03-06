"""
Simplified GraphRAG Engine
Using ChromaDB and Sentence Transformers for a working prototype
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import json
import asyncio
import hashlib

# Vector store and embeddings
import chromadb
from sentence_transformers import SentenceTransformer

# Text processing
import re
from collections import defaultdict, Counter

# Local imports
try:
    from .ingest.document_processor import ProcessedDocument, DocumentProcessor
except ImportError:
    from ingest.document_processor import ProcessedDocument, DocumentProcessor

class SimpleGraphRAGEngine:
    """Simplified GraphRAG engine using ChromaDB and basic entity extraction"""
    
    def __init__(
        self,
        chroma_path: str = "./chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ):
        self.chroma_path = Path(chroma_path)
        self.chroma_path.mkdir(exist_ok=True)
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize logger
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize document processor
        self.doc_processor = DocumentProcessor()
        
        # Initialize embedding model
        self.logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Initialize ChromaDB client
        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_path))
        
        # Collections for different types of data
        self.doc_collection = self.chroma_client.get_or_create_collection(
            name="documents",
            metadata={"description": "Document chunks"}
        )
        
        self.entity_collection = self.chroma_client.get_or_create_collection(
            name="entities",
            metadata={"description": "Extracted entities"}
        )
        
        # Simple entity patterns (can be enhanced)
        self.entity_patterns = {
            'PERSON': r'\\b[A-Z][a-z]+ [A-Z][a-z]+\\b',  # John Smith
            'ORGANIZATION': r'\\b[A-Z][a-zA-Z]* (?:Inc|Corp|LLC|Ltd|Company)\\b',  # TechCorp Inc
            'DATE': r'\\b\\d{1,2}/\\d{1,2}/\\d{4}\\b|\\b\\w+ \\d{1,2}, \\d{4}\\b',  # 03/15/2024 or March 15, 2024
            'MONEY': r'\\$\\d+(?:,\\d{3})*(?:\\.\\d{2})?\\b',  # $50,000.00
            'PROJECT': r'\\bProject [A-Z][a-z]*\\b'  # Project Alpha
        }
        
        self.logger.info("SimpleGraphRAG engine initialized")
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk = ' '.join(words[i:i + self.chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    
    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract simple entities using regex patterns"""
        entities = defaultdict(list)
        
        for entity_type, pattern in self.entity_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                entities[entity_type].append(match.strip())
        
        # Deduplicate
        for entity_type in entities:
            entities[entity_type] = list(set(entities[entity_type]))
        
        return dict(entities)
    
    async def ingest_document(self, processed_doc: ProcessedDocument) -> Dict[str, Any]:
        """Ingest a processed document into the system"""
        try:
            doc_id = f"{processed_doc.doc_type}_{hashlib.md5(processed_doc.content.encode()).hexdigest()[:8]}"
            
            # Chunk the document
            chunks = self._chunk_text(processed_doc.content)
            
            # Extract entities from the full document
            entities = self._extract_entities(processed_doc.content)
            
            # Store document chunks
            chunk_ids = []
            chunk_texts = []
            chunk_metadatas = []
            
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_chunk_{i}"
                chunk_ids.append(chunk_id)
                chunk_texts.append(chunk)
                chunk_metadatas.append({
                    **processed_doc.metadata,
                    'doc_type': processed_doc.doc_type,
                    'file_path': processed_doc.file_path or 'unknown',
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'parent_doc_id': doc_id
                })
            
            if chunk_texts:
                self.doc_collection.add(
                    documents=chunk_texts,
                    metadatas=chunk_metadatas,
                    ids=chunk_ids
                )
            
            # Store entities
            entity_ids = []
            entity_texts = []
            entity_metadatas = []
            
            for entity_type, entity_list in entities.items():
                for entity in entity_list:
                    entity_id = f"entity_{hashlib.md5(entity.encode()).hexdigest()[:8]}"
                    entity_ids.append(entity_id)
                    entity_texts.append(f"{entity_type}: {entity}")
                    entity_metadatas.append({
                        'entity_type': entity_type,
                        'entity_value': entity,
                        'source_doc_id': doc_id,
                        'file_path': processed_doc.file_path or 'unknown'
                    })
            
            if entity_texts:
                self.entity_collection.add(
                    documents=entity_texts,
                    metadatas=entity_metadatas,
                    ids=entity_ids
                )
            
            self.logger.info(f"Successfully ingested document: {doc_id} ({len(chunks)} chunks, {len(entity_texts)} entities)")
            
            return {
                'document_id': doc_id,
                'status': 'success',
                'content_length': len(processed_doc.content),
                'doc_type': processed_doc.doc_type,
                'chunks': len(chunks),
                'entities': len(entity_texts),
                'entity_types': list(entities.keys())
            }
            
        except Exception as e:
            self.logger.error(f"Failed to ingest document: {e}")
            return {
                'status': 'error',
                'error': str(e)
            }
    
    async def ingest_files(self, file_paths: List[Union[str, Path]]) -> List[Dict[str, Any]]:
        """Ingest multiple files"""
        results = []
        
        # Process documents
        processed_docs = self.doc_processor.process_batch(file_paths)
        
        # Ingest each document
        for doc in processed_docs:
            result = await self.ingest_document(doc)
            results.append({
                **result,
                'file_path': doc.file_path
            })
        
        return results
    
    async def query_graph(
        self,
        query: str,
        n_results: int = 5,
        include_entities: bool = True
    ) -> Dict[str, Any]:
        """Query the knowledge using hybrid document + entity search"""
        try:
            # Search documents
            doc_results = self.doc_collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            # Search entities if requested
            entity_results = None
            if include_entities:
                entity_results = self.entity_collection.query(
                    query_texts=[query],
                    n_results=n_results
                )
            
            # Combine and rank results
            combined_context = []
            
            if doc_results['documents'] and doc_results['documents'][0]:
                for i, doc in enumerate(doc_results['documents'][0]):
                    combined_context.append({
                        'type': 'document',
                        'content': doc,
                        'metadata': doc_results['metadatas'][0][i],
                        'distance': doc_results['distances'][0][i]
                    })
            
            if entity_results and entity_results['documents'] and entity_results['documents'][0]:
                for i, entity in enumerate(entity_results['documents'][0]):
                    combined_context.append({
                        'type': 'entity',
                        'content': entity,
                        'metadata': entity_results['metadatas'][0][i],
                        'distance': entity_results['distances'][0][i]
                    })
            
            # Sort by relevance (lower distance = more relevant)
            combined_context.sort(key=lambda x: x['distance'])
            
            # Generate a simple response
            response = self._generate_response(query, combined_context[:n_results])
            
            return {
                'response': response,
                'context': combined_context[:n_results],
                'query': query,
                'total_results': len(combined_context)
            }
            
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            return {
                'error': str(e),
                'query': query
            }
    
    def _generate_response(self, query: str, context: List[Dict]) -> str:
        """Generate a simple response based on retrieved context"""
        if not context:
            return "I couldn't find relevant information to answer your query."
        
        # Simple response generation - in production, you'd use an LLM here
        response_parts = [f"Based on the available information, here's what I found regarding '{query}':"]
        
        doc_contexts = [c for c in context if c['type'] == 'document']
        entity_contexts = [c for c in context if c['type'] == 'entity']
        
        if doc_contexts:
            response_parts.append("\\nRelevant document excerpts:")
            for i, ctx in enumerate(doc_contexts[:3], 1):
                content_preview = ctx['content'][:200] + "..." if len(ctx['content']) > 200 else ctx['content']
                response_parts.append(f"{i}. {content_preview}")
        
        if entity_contexts:
            response_parts.append("\\nRelated entities found:")
            entities_by_type = defaultdict(list)
            for ctx in entity_contexts:
                entity_type = ctx['metadata'].get('entity_type', 'UNKNOWN')
                entity_value = ctx['metadata'].get('entity_value', ctx['content'])
                entities_by_type[entity_type].append(entity_value)
            
            for entity_type, values in entities_by_type.items():
                unique_values = list(set(values))[:3]  # Show up to 3 unique values per type
                response_parts.append(f"- {entity_type}: {', '.join(unique_values)}")
        
        return "\\n".join(response_parts)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        try:
            doc_count = self.doc_collection.count()
            entity_count = self.entity_collection.count()
            
            return {
                'documents': doc_count,
                'entities': entity_count,
                'collections': ['documents', 'entities'],
                'chroma_path': str(self.chroma_path)
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get stats: {e}")
            return {'error': str(e)}
    
    def export_data(self, output_path: str = "./export.json") -> bool:
        """Export all data"""
        try:
            # Get all documents
            all_docs = self.doc_collection.get()
            all_entities = self.entity_collection.get()
            
            export_data = {
                'stats': self.get_stats(),
                'documents': {
                    'ids': all_docs.get('ids', []),
                    'documents': all_docs.get('documents', []),
                    'metadatas': all_docs.get('metadatas', [])
                },
                'entities': {
                    'ids': all_entities.get('ids', []),
                    'documents': all_entities.get('documents', []),
                    'metadatas': all_entities.get('metadatas', [])
                }
            }
            
            with open(output_path, 'w') as f:
                json.dump(export_data, f, indent=2)
                
            self.logger.info(f"Data exported to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Export failed: {e}")
            return False