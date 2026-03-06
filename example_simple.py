#!/usr/bin/env python3
"""
Simple GraphRAG Prototype Example
Working demo using ChromaDB and basic entity extraction
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from graphrag_engine_simple import SimpleGraphRAGEngine

async def main():
    print("🚀 Simple GraphRAG Prototype Demo")
    print("="*50)
    
    # Initialize the engine
    print("\\n📊 Initializing GraphRAG engine...")
    engine = SimpleGraphRAGEngine(
        chroma_path="./demo_chroma_simple",
        chunk_size=300,  # Smaller chunks for demo
        chunk_overlap=50
    )
    
    # Create sample documents
    print("\\n📝 Creating sample documents...")
    
    sample_dir = Path("./sample_docs")
    sample_dir.mkdir(exist_ok=True)
    
    # Sample document 1: Tech company info
    doc1_path = sample_dir / "company_info.txt"
    with open(doc1_path, 'w') as f:
        f.write("""TechCorp Inc. - Company Overview

Founded: 2020
Location: San Francisco, California
CEO: Jane Smith
CTO: Bob Johnson
Employees: 150

Products:
- CloudStorage Pro: Enterprise cloud storage solution
- DataAnalyzer: Business intelligence platform
- SecureComm: Encrypted messaging application

Recent News:
- Q4 2023: Raised $50M Series B funding led by Venture Partners
- January 2024: Acquired StartupX for their AI technology
- March 2024: Launched CloudStorage Pro 2.0 with advanced security features

Key Partnerships:
- Microsoft Azure: Cloud infrastructure partner
- Google Cloud: Data analytics integration
- Amazon Web Services: Backup and disaster recovery""")
    
    # Sample document 2: Project details
    doc2_path = sample_dir / "project_alpha.txt"
    with open(doc2_path, 'w') as f:
        f.write("""Project Alpha - AI-Powered Customer Support

Project Manager: Sarah Wilson
Lead Developer: Mike Chen
Data Scientist: Dr. Lisa Park
Timeline: 6 months (January 2024 - June 2024)
Budget: $300,000

Objectives:
1. Develop AI chatbot for customer support
2. Integrate with existing CRM system
3. Reduce support ticket volume by 40%
4. Improve customer satisfaction scores

Technology Stack:
- Frontend: React.js, TypeScript
- Backend: Python, FastAPI
- AI/ML: OpenAI GPT-4, LangChain
- Database: PostgreSQL, Redis
- Deployment: Docker, Kubernetes, AWS

Key Milestones:
- Phase 1: Requirements gathering and system design
- Phase 2: Core chatbot development and training
- Phase 3: Integration with CRM and testing
- Phase 4: Production deployment and monitoring""")
    
    print(f"   Created: {doc1_path}")
    print(f"   Created: {doc2_path}")
    
    # Ingest the documents
    print("\\n📥 Ingesting documents...")
    files_to_ingest = [doc1_path, doc2_path]
    
    results = await engine.ingest_files(files_to_ingest)
    
    successful = sum(1 for r in results if r['status'] == 'success')
    print(f"   ✅ Successfully ingested {successful}/{len(results)} documents")
    
    for result in results:
        if result['status'] == 'success':
            file_name = Path(result['file_path']).name
            print(f"   📄 {file_name}: {result['chunks']} chunks, {result['entities']} entities")
            if result.get('entity_types'):
                print(f"      Entities: {', '.join(result['entity_types'])}")
    
    # Show statistics
    print("\\n📊 System Statistics:")
    stats = engine.get_stats()
    if 'error' not in stats:
        print(f"   Documents: {stats['documents']} chunks")
        print(f"   Entities: {stats['entities']}")
        print(f"   Collections: {', '.join(stats['collections'])}")
    
    # Example queries
    queries = [
        "Who is the CEO of TechCorp?",
        "What is Project Alpha about?",
        "How much funding did TechCorp raise?",
        "Who is working on the AI chatbot project?",
        "What is the budget for Project Alpha?",
        "What products does TechCorp make?"
    ]
    
    print("\\n🔍 Running example queries...")
    print("="*60)
    
    for i, query in enumerate(queries, 1):
        print(f"\\n📋 Query {i}: {query}")
        print("-" * 50)
        
        try:
            result = await engine.query_graph(query, n_results=3, include_entities=True)
            
            if 'error' in result:
                print(f"❌ Error: {result['error']}")
            else:
                print("🤖 Response:")
                print(result['response'])
                
                # Show context details
                if result.get('context'):
                    print(f"\\n📚 Found {result['total_results']} relevant items:")
                    for j, ctx in enumerate(result['context'][:2]):  # Show top 2
                        ctx_type = "📄" if ctx['type'] == 'document' else "🏷️"
                        print(f"   {ctx_type} {ctx['type'].title()} (relevance: {ctx['distance']:.3f})")
                        if ctx['type'] == 'entity':
                            entity_info = ctx['metadata']
                            print(f"      {entity_info.get('entity_type', 'UNKNOWN')}: {entity_info.get('entity_value', 'N/A')}")
                        else:
                            preview = ctx['content'][:100] + "..." if len(ctx['content']) > 100 else ctx['content']
                            print(f"      {preview}")
                        
        except Exception as e:
            print(f"❌ Query failed: {e}")
        
        print()
    
    # Export results
    print("\\n💾 Exporting data...")
    export_success = engine.export_data("./demo_export_simple.json")
    if export_success:
        print("   ✅ Data exported to ./demo_export_simple.json")
    
    print("\\n🎉 Demo completed!")
    print("\\nWhat happened:")
    print("1. ✅ Documents were processed and chunked")
    print("2. ✅ Entities were extracted using regex patterns")
    print("3. ✅ Content was stored in ChromaDB vector store")
    print("4. ✅ Queries used semantic search to find relevant info")
    print("5. ✅ Responses combined document chunks and entity matches")
    
    print("\\n🔧 This is a simplified prototype that demonstrates:")
    print("   • Multi-document ingestion and chunking")
    print("   • Basic entity extraction (Person, Organization, Date, Money)")
    print("   • Hybrid search (documents + entities)")
    print("   • Semantic similarity matching")
    print("\\n🚀 Ready for integration with full GraphRAG systems!")

if __name__ == '__main__':
    asyncio.run(main())