#!/usr/bin/env python3
"""
GraphRAG Prototype Example
Uses LightRAG + Claude for real entity extraction, graph construction, and RAG queries.
"""

import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from graphrag_engine import GraphRAGEngine


async def main():
    print("GraphRAG Prototype Demo (LightRAG + Claude)")
    print("=" * 55)

    # ----------------------------------------------------------------
    # 1. Initialize
    # ----------------------------------------------------------------
    print("\n[1] Initializing GraphRAG engine ...")
    engine = GraphRAGEngine(
        working_dir="./lightrag_working",
        llm_model="claude-sonnet-4-20250514",
    )

    # ----------------------------------------------------------------
    # 2. Sample documents
    # ----------------------------------------------------------------
    sample_dir = Path("./sample_docs")
    sample_dir.mkdir(exist_ok=True)

    doc1 = sample_dir / "company_info.txt"
    doc1.write_text("""\
TechCorp Inc. - Company Overview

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
- Amazon Web Services: Backup and disaster recovery
""")

    doc2 = sample_dir / "project_alpha.txt"
    doc2.write_text("""\
Project Alpha - AI-Powered Customer Support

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
- Phase 4: Production deployment and monitoring
""")

    doc3 = sample_dir / "meeting_notes.txt"
    doc3.write_text("""\
Weekly Engineering Meeting - March 15, 2024

Attendees:
- Bob Johnson (CTO)
- Sarah Wilson (Project Manager)
- Mike Chen (Lead Developer)
- Dr. Lisa Park (Data Scientist)
- Alex Thompson (DevOps Engineer)

Agenda Items:

1. Project Alpha Progress Update
   - Chatbot training data collection: 80% complete
   - API integration with CRM: In progress, some authentication issues
   - Performance testing: Scheduled for next week
   - Action: Mike to resolve CRM auth issues by Friday

2. Infrastructure Scaling
   - Current server load at 85% capacity
   - Planning to add 3 more AWS instances
   - Migration to Kubernetes cluster approved
   - Action: Alex to prepare migration plan

3. Security Audit Results
   - External audit completed by CyberSec Inc.
   - 2 critical vulnerabilities found and patched
   - SSL certificate renewal needed by April 1st
   - Action: Security team to implement additional monitoring

4. Q2 Roadmap Planning
   - CloudStorage Pro 3.0 features discussion
   - Customer feedback integration priority
   - New hire planning: 2 frontend developers needed
   - Budget allocation for AI research team

Next Meeting: March 22, 2024
""")

    print(f"   Sample docs: {doc1.name}, {doc2.name}, {doc3.name}")

    # ----------------------------------------------------------------
    # 3. Ingest
    # ----------------------------------------------------------------
    print("\n[2] Ingesting documents (Claude extracts entities & relationships) ...")
    results = await engine.ingest_files([doc1, doc2, doc3])
    for r in results:
        name = Path(r.get("file_path", "")).name
        print(f"   {name}: {r['status']}")

    # ----------------------------------------------------------------
    # 4. Query
    # ----------------------------------------------------------------
    queries = [
        ("Who is the CEO of TechCorp?", "local"),
        ("What is Project Alpha about?", "global"),
        ("How much funding did TechCorp raise?", "hybrid"),
        ("Who is working on the AI chatbot project?", "hybrid"),
        ("What products does TechCorp make?", "local"),
        ("What security concerns were discussed in the meeting?", "global"),
    ]

    print("\n[3] Running queries ...")
    print("-" * 55)

    for question, mode in queries:
        print(f"\nQ ({mode}): {question}")
        result = await engine.query(question, mode=mode)
        if "error" in result:
            print(f"   ERROR: {result['error']}")
        else:
            resp = result.get("response") or "(no response)"
            if len(resp) > 600:
                resp = resp[:600] + " ..."
            print(f"A: {resp}")

    # ----------------------------------------------------------------
    # 5. Stats
    # ----------------------------------------------------------------
    stats = await engine.get_stats()
    print(f"\n[4] Stats: {stats}")

    await engine.finalize()
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
