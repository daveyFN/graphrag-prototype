#!/usr/bin/env python3
"""
GraphRAG Prototype Setup Script
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"   ✅ Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Failed: {e.stderr.strip()}")
        return False

def main():
    print("🚀 GraphRAG Prototype Setup")
    print("="*40)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    
    # Create necessary directories
    print("\\n📁 Creating directories...")
    directories = [
        "./lightrag_working",
        "./chroma_db", 
        "./sample_docs",
        "./temp"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(exist_ok=True)
        print(f"   📂 {dir_path}")
    
    # Install dependencies
    print("\\n📦 Installing dependencies...")
    if not run_command("pip install -r requirements.txt", "Installing Python packages"):
        print("\\n❌ Failed to install dependencies. Try manually:")
        print("   pip install -r requirements.txt")
        return
    
    # Test imports
    print("\\n🧪 Testing imports...")
    test_imports = [
        "import lightrag",
        "import chromadb", 
        "import sentence_transformers",
        "import PyPDF2",
        "import docx",
        "from PIL import Image"
    ]
    
    all_imports_successful = True
    for import_test in test_imports:
        try:
            exec(import_test)
            module_name = import_test.split()[-1]
            print(f"   ✅ {module_name}")
        except ImportError as e:
            print(f"   ❌ {import_test}: {e}")
            all_imports_successful = False
    
    if not all_imports_successful:
        print("\\n⚠️  Some imports failed. The prototype may not work correctly.")
        return
    
    # Create environment file template
    env_path = Path(".env")
    if not env_path.exists():
        print("\\n🔧 Creating environment template...")
        with open(env_path, 'w') as f:
            f.write("""# GraphRAG Configuration
# Add your API keys here (optional)

# OpenAI API Key (for LightRAG)
# OPENAI_API_KEY=your_openai_api_key_here

# Azure OpenAI (alternative)
# AZURE_OPENAI_API_KEY=your_azure_key
# AZURE_OPENAI_ENDPOINT=your_azure_endpoint

# Neo4j Database (optional)
# NEO4J_URI=bolt://localhost:7687
# NEO4J_USER=neo4j
# NEO4J_PASSWORD=password
""")
        print(f"   ✅ Created {env_path}")
        print("   ℹ️  Edit .env file to add your API keys")
    
    print("\\n🎉 Setup completed successfully!")
    print("\\n🚀 Quick Start:")
    print("1. Run the demo:")
    print("   python example.py")
    print("\\n2. Use the CLI:")
    print("   python cli.py ingest sample_docs/*.txt")
    print("   python cli.py query 'What is Project Alpha?'")
    print("\\n3. Check the README.md for more details")

if __name__ == '__main__':
    main()