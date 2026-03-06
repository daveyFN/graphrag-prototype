# GraphRAG Document Ingestion Prototype

## Overview
This prototype demonstrates multi-format document ingestion with entity extraction and GraphRAG capabilities using LightRAG. It processes various document types, extracts entities and relationships, and enables natural language querying over the structured knowledge graph.

## Features
- **Multi-format ingestion**: Documents (PDF, DOCX, TXT), images, audio files
- **Entity extraction**: Automated using LightRAG with customizable LLM models
- **Hybrid storage**: ChromaDB for vector search + LightRAG's graph storage
- **GraphRAG queries**: Natural language querying with multiple modes (naive, local, global, hybrid)
- **CLI interface**: Easy command-line interaction
- **Export capabilities**: Export knowledge graph for analysis

## Architecture

```
Document Files → Document Processor → LightRAG Engine → Knowledge Graph
     ↓                    ↓                 ↓              ↓
[PDF, DOCX, TXT,    [Text Extraction,   [Entity        [Entities +
 Images, Audio]      Metadata]           Extraction]     Relationships]
                                             ↓              ↓
                                        ChromaDB ←→ GraphRAG Queries
                                      [Vector Store]   [Natural Language]
```

## Quick Start

### 1. Setup
```bash
# Run setup script
python setup.py

# Or install manually:
pip install -r requirements.txt
```

### 2. Run Demo
```bash
python example.py
```

### 3. Use CLI
```bash
# Ingest documents
python cli.py ingest sample_docs/*.txt

# Query the knowledge graph
python cli.py query "Who is the CEO of TechCorp?"

# Get statistics
python cli.py stats

# Export graph
python cli.py export --output my_graph.json
```

## Usage Examples

### Document Ingestion
```python
from graphrag_engine import GraphRAGEngine
import asyncio

async def ingest_documents():
    engine = GraphRAGEngine()
    
    # Ingest multiple files
    results = await engine.ingest_files([
        "company_info.pdf",
        "project_docs.docx", 
        "meeting_notes.txt"
    ])
    
    for result in results:
        print(f"Ingested: {result['file_path']} - {result['status']}")

asyncio.run(ingest_documents())
```

### Querying
```python
async def query_knowledge():
    engine = GraphRAGEngine()
    
    # Different query modes
    result = await engine.query_graph(
        "What are the main risks in Project Alpha?",
        mode="hybrid"  # naive, local, global, or hybrid
    )
    
    print("Answer:", result['graphrag_response'])
    print("Sources:", len(result['vector_context']['documents']))

asyncio.run(query_knowledge())
```

## Configuration

### Environment Variables (.env file)
```bash
# OpenAI API Key (for LightRAG)
OPENAI_API_KEY=your_openai_api_key_here

# Azure OpenAI (alternative)
AZURE_OPENAI_API_KEY=your_azure_key
AZURE_OPENAI_ENDPOINT=your_azure_endpoint
```

### Custom Configuration
```python
engine = GraphRAGEngine(
    working_dir="./custom_lightrag",
    chroma_path="./custom_chroma", 
    embedding_model="sentence-transformers/all-mpnet-base-v2"
)
```

## Supported File Types

| Type | Extensions | Processing |
|------|------------|------------|
| **Text** | .txt, .md | Direct text extraction |
| **PDF** | .pdf | PyPDF2 text extraction |
| **Word** | .docx | python-docx extraction |
| **Images** | .jpg, .png, .gif | Metadata + OCR placeholder |
| **Audio** | .wav, .mp3, .m4a | Speech-to-text placeholder |

## Query Modes

- **naive**: Simple retrieval-based answers
- **local**: Entity-focused local graph reasoning
- **global**: Community-level global reasoning
- **hybrid**: Combines local and global approaches (recommended)

## CLI Reference

### Ingestion
```bash
python cli.py ingest [files...] [options]

Options:
  --working-dir DIR     LightRAG working directory (default: ./lightrag_working)
  --chroma-path DIR     ChromaDB path (default: ./chroma_db)
```

### Querying
```bash
python cli.py query "your question" [options]

Options:
  --mode MODE           Query mode: naive|local|global|hybrid (default: hybrid)
  --context-only        Return only context, no generated answer
  --working-dir DIR     LightRAG working directory
  --chroma-path DIR     ChromaDB path
```

### Statistics
```bash
python cli.py stats [options]

Options:
  --working-dir DIR     LightRAG working directory
  --chroma-path DIR     ChromaDB path
```

### Export
```bash
python cli.py export [options]

Options:
  --output FILE         Output JSON file (default: ./graph_export.json)
  --working-dir DIR     LightRAG working directory
  --chroma-path DIR     ChromaDB path
```

## AWS Deployment Preparation

This prototype is designed for eventual AWS/Amplify deployment:

1. **Containerization**: Already built for Docker environments
2. **Storage**: ChromaDB can be replaced with AWS Vector Store, LightRAG with S3
3. **Compute**: Functions can be converted to Lambda or ECS tasks
4. **API**: CLI can be wrapped in API Gateway endpoints

### Next Steps for AWS Migration:
- Replace local storage with S3/DynamoDB
- Use Amazon Bedrock for LLM calls
- Deploy with AWS CDK/CloudFormation
- Add API Gateway for web interface

## Troubleshooting

### Import Errors
```bash
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

### Memory Issues with Large Documents
```python
# Process documents in smaller batches
engine = GraphRAGEngine()
batch_size = 10
for i in range(0, len(files), batch_size):
    batch = files[i:i+batch_size]
    await engine.ingest_files(batch)
```

### Performance Tuning
- Use smaller embedding models for faster processing
- Adjust LightRAG chunk sizes for your use case
- Consider GPU acceleration for large-scale processing

## Development

### Project Structure
```
graphrag_prototype/
├── src/
│   ├── ingest/
│   │   └── document_processor.py
│   └── graphrag_engine.py
├── cli.py
├── example.py
├── setup.py
├── requirements.txt
└── README.md
```

### Running Tests
```bash
# Run the example script
python example.py

# Test individual components
python -c "from src.graphrag_engine import GraphRAGEngine; print('✅ Import successful')"
```

docker compose up -d --build 2>&1 | tail -5



## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes and test
4. Submit a pull request




## License

MIT License - see LICENSE file for details.