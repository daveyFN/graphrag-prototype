#!/usr/bin/env python3
"""
Test Your Document with GraphRAG
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from graphrag_engine_simple import SimpleGraphRAGEngine

async def test_document():
    print("🔍 Testing Your PDF with GraphRAG Prototype")
    print("="*60)
    
    # Initialize engine
    print("\n📊 Initializing GraphRAG engine...")
    engine = SimpleGraphRAGEngine(
        chroma_path="./test_real_chroma",
        chunk_size=400,
        chunk_overlap=50
    )
    
    # Test document path
    doc_path = "./test_document.pdf"
    
    if not Path(doc_path).exists():
        print(f"❌ Document not found: {doc_path}")
        return
    
    print(f"\n📄 Processing document: {Path(doc_path).name}")
    
    # Ingest the document
    results = await engine.ingest_files([doc_path])
    
    if not results or results[0]['status'] != 'success':
        print("❌ Failed to process document")
        if results:
            print(f"Error: {results[0].get('error', 'unknown')}")
        return
    
    result = results[0]
    print(f"✅ Successfully processed!")
    print(f"   📊 Content length: {result['content_length']} characters")
    print(f"   📄 Document type: {result['doc_type']}")
    print(f"   🧩 Chunks created: {result['chunks']}")
    print(f"   🏷️ Entities found: {result['entities']}")
    if result.get('entity_types'):
        print(f"   📋 Entity types: {', '.join(result['entity_types'])}")
    
    # Show statistics
    print("\n📊 System Statistics:")
    stats = engine.get_stats()
    if 'error' not in stats:
        print(f"   Documents: {stats['documents']} chunks")
        print(f"   Entities: {stats['entities']}")
    
    # Test some generic queries on the content
    test_queries = [
        "What is this document about?",
        "What are the main topics discussed?",
        "Are there any names mentioned?", 
        "What dates are mentioned?",
        "What locations are mentioned?",
        "What numbers or amounts are mentioned?"
    ]
    
    print("\n🔍 Testing queries on your document...")
    print("="*60)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📋 Query {i}: {query}")
        print("-" * 50)
        
        try:
            result = await engine.query_graph(query, n_results=3)
            
            if 'error' in result:
                print(f"❌ Error: {result['error']}")
                continue
                
            print("🤖 Response:")
            print(result['response'])
            
            # Show most relevant context
            if result.get('context'):
                print(f"\n📚 Most relevant content (distance: {result['context'][0]['distance']:.3f}):")
                preview = result['context'][0]['content'][:300] + "..." if len(result['context'][0]['content']) > 300 else result['context'][0]['content']
                print(f"   \"{preview}\"")
                
        except Exception as e:
            print(f"❌ Query failed: {e}")
    
    # Export the results
    print(f"\n💾 Exporting analysis of your document...")
    export_success = engine.export_data("./your_document_analysis.json")
    if export_success:
        print("   ✅ Analysis exported to ./your_document_analysis.json")
    
    print("\n🎉 Analysis complete!")
    print("Your document has been successfully processed and is now queryable!")
    print("\nYou can now ask specific questions about the content using:")
    print("   python test_your_doc.py")

if __name__ == '__main__':
    asyncio.run(test_document())