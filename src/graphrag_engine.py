"""
Multimodal GraphRAG Engine using RAG-Anything
Handles multimodal document processing, entity extraction, graph construction,
and RAG queries via Claude + local embeddings.
"""

import os
import logging
import asyncio
import base64
import contextvars
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

import numpy as np
from anthropic import AsyncAnthropic
from sentence_transformers import SentenceTransformer

# Context var to override the LLM model for query-time synthesis.
# When set, the LLM callback uses this instead of the extraction model.
_query_model_override: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_query_model_override", default=None
)
from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.utils import EmbeddingFunc
from lightrag.prompt import PROMPTS
from raganything import RAGAnything, RAGAnythingConfig

# ---------------------------------------------------------------------------
# Patch LightRAG extraction prompt for stronger entity normalization
# ---------------------------------------------------------------------------
# The default prompt says "ensure consistent naming" but doesn't enforce
# canonical forms. We replace the entity_name instruction with stricter rules
# so the LLM produces mergeable names across chunks.

_ORIGINAL_ENTITY_NAME_INSTRUCTION = (
    '`entity_name`: The name of the entity. If the entity name is '
    'case-insensitive, capitalize the first letter of each significant '
    'word (title case). Ensure **consistent naming** across the entire '
    'extraction process.'
)
_ENHANCED_ENTITY_NAME_INSTRUCTION = (
    '`entity_name`: The **canonical, singular, title-case** name of the '
    'entity. Apply these normalization rules strictly:\n'
    '            - **Title Case**: Capitalize the first letter of each '
    'significant word (e.g., "Machine Learning" not "machine learning").\n'
    '            - **Singular form**: Always use the singular '
    '(e.g., "Neural Network" not "Neural Networks").\n'
    '            - **Full canonical name on first mention**, then reuse '
    'that exact string everywhere. Never introduce abbreviation variants '
    'as separate entities (e.g., always "Artificial Intelligence", never '
    'also "AI" as a separate entity).\n'
    '            - **Most specific common name**: Prefer the widely '
    'recognized name over verbose descriptions '
    '(e.g., "Python" not "Python Programming Language").\n'
    '            - **No trailing qualifiers**: Strip phrases like '
    '"framework", "tool", "system", "approach" unless they are part of '
    'the proper name (e.g., "React" not "React Framework", but '
    '"Apache Spark" is fine).\n'
    '            - **Consistent naming** across the entire extraction — '
    'the same real-world entity must always produce the same entity_name '
    'string.'
)

if _ORIGINAL_ENTITY_NAME_INSTRUCTION in PROMPTS.get("entity_extraction_system_prompt", ""):
    PROMPTS["entity_extraction_system_prompt"] = PROMPTS[
        "entity_extraction_system_prompt"
    ].replace(_ORIGINAL_ENTITY_NAME_INSTRUCTION, _ENHANCED_ENTITY_NAME_INSTRUCTION)

try:
    from .ingest.document_processor import ProcessedDocument, DocumentProcessor
except ImportError:
    from ingest.document_processor import ProcessedDocument, DocumentProcessor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Anthropic LLM callback (text)
# ---------------------------------------------------------------------------

async def anthropic_llm_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> str:
    """
    LLM callback for RAG-Anything / LightRAG.

    Signature matches RAG-Anything's expected:
        async def func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str

    LightRAG injects 'hashing_kv' into kwargs carrying global_config with the
    model name. We strip that and other LightRAG-specific kwargs before calling
    the Anthropic API.
    """
    # Extract model name from LightRAG's hashing_kv config if present
    hashing_kv = kwargs.pop("hashing_kv", None)
    model_name = os.getenv("EXTRACTION_MODEL", "claude-haiku-4-5-20251001")
    if hashing_kv and hasattr(hashing_kv, "global_config"):
        model_name = hashing_kv.global_config.get("llm_model_name", model_name)

    # If a query-time override is active, use the query model instead
    override = _query_model_override.get()
    if override:
        model_name = override

    # Strip LightRAG-specific kwargs the Anthropic API doesn't understand
    kwargs.pop("keyword_extraction", None)
    kwargs.pop("enable_cot", None)
    timeout = kwargs.pop("timeout", None)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    client = AsyncAnthropic(api_key=api_key, timeout=timeout)

    messages: list[dict[str, Any]] = []
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    create_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": int(os.getenv("MAX_TOKENS", "4096")),
    }
    if system_prompt:
        create_kwargs["system"] = system_prompt

    # Retry with exponential backoff on rate limits
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = await client.messages.create(**create_kwargs)
            logger.info(
                f"LLM usage ({model_name}): "
                f"{response.usage.input_tokens}in/{response.usage.output_tokens}out"
            )
            return response.content[0].text
        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                wait = 2 ** attempt * 15  # 15s, 30s, 60s, 120s, 240s
                logger.warning(
                    f"Rate limited, waiting {wait}s (attempt {attempt + 1}/{max_retries})"
                )
                await asyncio.sleep(wait)
            else:
                raise
    raise RuntimeError("Max retries exceeded for Anthropic rate limit")


# ---------------------------------------------------------------------------
# Anthropic Vision callback
# ---------------------------------------------------------------------------

def _convert_openai_messages_to_anthropic(
    openai_messages: list[dict],
) -> list[dict]:
    """
    Convert OpenAI-format messages (as RAG-Anything builds them) to
    Anthropic format.

    Key differences:
      - OpenAI: {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
      - Anthropic: {"type": "image", "source": {"type": "base64", ...}}
      - OpenAI: system role in messages array
      - Anthropic: system is top-level parameter, not in messages
    """
    result = []
    for msg in openai_messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if role == "system":
            result.append({"role": "system", "content": content})
            continue

        if isinstance(content, str):
            result.append({"role": role, "content": content})
        elif isinstance(content, list):
            anthropic_blocks = []
            for block in content:
                if block.get("type") == "text":
                    anthropic_blocks.append({"type": "text", "text": block["text"]})
                elif block.get("type") == "image_url":
                    url = block["image_url"]["url"]
                    if url.startswith("data:"):
                        parts = url.split(",", 1)
                        header = parts[0]  # "data:image/jpeg;base64"
                        b64_data = parts[1]
                        media_type = header.split(":")[1].split(";")[0]
                        anthropic_blocks.append({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64_data,
                            },
                        })
                else:
                    anthropic_blocks.append(block)
            result.append({"role": role, "content": anthropic_blocks})
        else:
            result.append({"role": role, "content": content})
    return result


async def anthropic_vision_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    image_data: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> str:
    """
    Vision callback for RAG-Anything.

    Handles three calling patterns:
      1. messages=<pre-built VLM messages> (multimodal VLM query)
      2. image_data=<base64 string> (single image analysis)
      3. Neither (text-only fallback → delegates to anthropic_llm_complete)
    """
    # Strip LightRAG-injected kwargs
    kwargs.pop("hashing_kv", None)
    kwargs.pop("keyword_extraction", None)
    kwargs.pop("enable_cot", None)
    timeout = kwargs.pop("timeout", None)

    vision_model = os.getenv(
        "VISION_MODEL", os.getenv("EXTRACTION_MODEL", "claude-haiku-4-5-20251001")
    )
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    client = AsyncAnthropic(api_key=api_key, timeout=timeout)

    if messages:
        # Pre-built VLM messages from RAG-Anything (OpenAI format)
        anthropic_messages = _convert_openai_messages_to_anthropic(messages)
        sys_prompt = None
        for msg in anthropic_messages:
            if msg.get("role") == "system":
                sys_prompt = msg["content"]
        create_kwargs = {
            "model": vision_model,
            "messages": [m for m in anthropic_messages if m["role"] != "system"],
            "max_tokens": int(os.getenv("MAX_TOKENS", "4096")),
        }
        if sys_prompt:
            create_kwargs["system"] = sys_prompt

    elif image_data:
        # Single image + prompt — detect format from base64 magic bytes
        media_type = "image/jpeg"
        if image_data.startswith("iVBOR"):
            media_type = "image/png"
        elif image_data.startswith("UklGR"):
            media_type = "image/webp"
        elif image_data.startswith("R0lGOD"):
            media_type = "image/gif"

        user_content = [
            {"type": "text", "text": prompt},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": image_data,
                },
            },
        ]
        create_kwargs = {
            "model": vision_model,
            "messages": [{"role": "user", "content": user_content}],
            "max_tokens": int(os.getenv("MAX_TOKENS", "4096")),
        }
        if system_prompt:
            create_kwargs["system"] = system_prompt

    else:
        # Text-only fallback
        return await anthropic_llm_complete(
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            **kwargs,
        )

    # Retry with exponential backoff
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = await client.messages.create(**create_kwargs)
            logger.info(
                f"Vision usage ({vision_model}): "
                f"{response.usage.input_tokens}in/{response.usage.output_tokens}out"
            )
            return response.content[0].text
        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                wait = 2 ** attempt * 15
                logger.warning(
                    f"Rate limited (vision), waiting {wait}s "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                await asyncio.sleep(wait)
            else:
                raise
    raise RuntimeError("Max retries exceeded for Anthropic vision rate limit")


# ---------------------------------------------------------------------------
# Embedding wrapper (local SentenceTransformers, no API key needed)
# ---------------------------------------------------------------------------

def _make_embedding_func(model: SentenceTransformer):
    """Create an async embedding function from a SentenceTransformer model."""
    async def _embed(texts: list[str], **kwargs) -> np.ndarray:
        return model.encode(texts, convert_to_numpy=True).astype(np.float32)
    return _embed


# ---------------------------------------------------------------------------
# Main Engine Class
# ---------------------------------------------------------------------------

class MultimodalGraphRAGEngine:
    """
    GraphRAG engine wrapping RAG-Anything with Claude LLM/vision
    and local SentenceTransformer embeddings.
    """

    def __init__(
        self,
        working_dir: str = "./lightrag_working",
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        extraction_model: str = "claude-haiku-4-5-20251001",
        query_model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 4096,
        enable_mineru: bool = False,
        parser_output_dir: str = "./parser_output",
    ):
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.extraction_model = extraction_model
        self.query_model = query_model
        self.max_tokens = max_tokens
        self.enable_mineru = enable_mineru

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Store in env for callback functions to read
        os.environ.setdefault("EXTRACTION_MODEL", extraction_model)
        os.environ.setdefault("QUERY_MODEL", query_model)
        os.environ.setdefault("MAX_TOKENS", str(max_tokens))

        # Local embedding model
        self.logger.info(f"Loading embedding model: {embedding_model_name}")
        self._st_model = SentenceTransformer(embedding_model_name)
        self._embedding_dim = self._st_model.get_sentence_embedding_dimension()

        # RAG-Anything config (parser is always mineru; our enable_mineru flag
        # controls whether we route documents through process_document_complete
        # or use the legacy text processor + insert_content_list)
        self._config = RAGAnythingConfig(
            working_dir=str(self.working_dir),
            parser="mineru",
            parser_output_dir=parser_output_dir,
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
        )

        # Build embedding func in LightRAG's expected wrapper
        self._embedding_func = EmbeddingFunc(
            embedding_dim=self._embedding_dim,
            max_token_size=512,
            func=_make_embedding_func(self._st_model),
        )

        # Pre-initialize LightRAG directly so RAG-Anything can use it
        # without requiring MinerU parser to be installed for queries.
        self._lightrag = LightRAG(
            working_dir=str(self.working_dir),
            llm_model_func=anthropic_llm_complete,
            llm_model_name=extraction_model,
            llm_model_max_async=4,
            llm_model_kwargs={"max_tokens": max_tokens},
            embedding_func=self._embedding_func,
            chunk_token_size=3000,
            chunk_overlap_token_size=200,
            entity_extract_max_gleaning=0,
            addon_params={
                "entity_types": [
                    "Customer",
                    "Property",
                    "Technician",
                    "Equipment",
                    "Service",
                    "Part",
                ],
            },
        )

        # RAGAnything instance with pre-initialized LightRAG
        self.rag = RAGAnything(
            config=self._config,
            lightrag=self._lightrag,
            llm_model_func=anthropic_llm_complete,
            vision_model_func=anthropic_vision_complete,
            embedding_func=self._embedding_func,
        )

        # Skip parser installation check -- we only need the parser when
        # enable_mineru=True and we route through process_document_complete.
        # For text/image ingestion via insert_content_list, no parser is needed.
        if not enable_mineru:
            self.rag._parser_installation_checked = True

        self._initialized = False

        # Legacy document processor for text-based fallback
        self._legacy_processor = DocumentProcessor()

        self.logger.info(
            f"MultimodalGraphRAGEngine created (extraction={extraction_model}, "
            f"query={query_model}, embed_dim={self._embedding_dim}, "
            f"mineru={'on' if enable_mineru else 'off'})"
        )

    async def _ensure_init(self):
        """Ensure LightRAG storages are initialized."""
        if not self._initialized:
            await self._lightrag.initialize_storages()
            self._initialized = True

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    async def ingest_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Ingest a single file.

        Routing:
          - PDF/DOCX with MinerU enabled → process_document_complete (full multimodal)
          - Images → insert_content_list with image type
          - Everything else → legacy text extraction → insert_content_list with text type
        """
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()

        try:
            if self.enable_mineru and suffix in (".pdf", ".pptx", ".docx", ".doc"):
                self.logger.info(f"Processing {file_path.name} with MinerU parser")
                await self.rag.process_document_complete(
                    file_path=str(file_path),
                )
                return {
                    "status": "success",
                    "file_path": str(file_path),
                    "method": "mineru",
                    "doc_type": suffix.lstrip("."),
                }

            elif suffix in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
                self.logger.info(f"Processing image {file_path.name}")
                content_list = [
                    {
                        "type": "image",
                        "img_path": str(file_path.resolve()),
                        "image_caption": [],
                        "page_idx": 0,
                    }
                ]
                await self.rag.insert_content_list(
                    content_list=content_list,
                    file_path=str(file_path),
                )
                return {
                    "status": "success",
                    "file_path": str(file_path),
                    "method": "image_direct",
                    "doc_type": "image",
                }

            else:
                self.logger.info(f"Processing {file_path.name} with legacy processor")
                processed_doc = self._legacy_processor.process_file(file_path)
                content_list = [
                    {
                        "type": "text",
                        "text": processed_doc.content,
                        "page_idx": 0,
                    }
                ]
                await self.rag.insert_content_list(
                    content_list=content_list,
                    file_path=str(file_path),
                )
                return {
                    "status": "success",
                    "file_path": str(file_path),
                    "method": "legacy_text",
                    "doc_type": processed_doc.doc_type,
                    "content_length": len(processed_doc.content),
                }

        except Exception as e:
            self.logger.error(f"Failed to ingest {file_path}: {e}")
            return {"status": "error", "error": str(e), "file_path": str(file_path)}

    async def ingest_files(self, file_paths: List[Union[str, Path]]) -> List[Dict[str, Any]]:
        """Process and ingest multiple files."""
        results = []
        for fp in file_paths:
            result = await self.ingest_file(fp)
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    async def query(
        self,
        question: str,
        mode: str = "hybrid",
        only_context: bool = False,
        multimodal_content: list[dict] | None = None,
        top_k: int | None = None,
        chunk_top_k: int | None = None,
    ) -> Dict[str, Any]:
        """
        Query the knowledge graph.

        Modes: naive, local, global, hybrid, mix
        If only_context=True, returns raw retrieved context without LLM synthesis.
        """
        await self._ensure_init()
        # Use the query model (Sonnet) for synthesis, not the extraction model
        token = _query_model_override.set(self.query_model)
        try:
            if only_context:
                # Go through LightRAG directly with only_need_context=True.
                # This skips the LLM generation step entirely and returns
                # raw entities, relationships, and text chunks.
                param_kwargs: dict = {"mode": mode, "only_need_context": True}
                if top_k is not None:
                    param_kwargs["top_k"] = top_k
                if chunk_top_k is not None:
                    param_kwargs["chunk_top_k"] = chunk_top_k
                result = await self._lightrag.aquery(
                    question,
                    param=QueryParam(**param_kwargs),
                )
            elif multimodal_content:
                result = await self.rag.aquery_with_multimodal(
                    query=question,
                    multimodal_content=multimodal_content,
                    mode=mode,
                )
            else:
                result = await self.rag.aquery(
                    query=question,
                    mode=mode,
                )

            # LightRAG may return a streaming iterator; consume it
            if hasattr(result, "__aiter__"):
                chunks = []
                async for chunk in result:
                    chunks.append(chunk)
                result = "".join(chunks)

            return {
                "response": result,
                "query": question,
                "mode": mode,
            }
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            return {"error": str(e), "query": question, "mode": mode}
        finally:
            _query_model_override.reset(token)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    async def get_stats(self) -> Dict[str, Any]:
        """Return basic stats about the knowledge graph."""
        kg_files = list(self.working_dir.glob("*.json"))
        graphml = list(self.working_dir.glob("*.graphml"))
        return {
            "working_dir": str(self.working_dir),
            "json_files": len(kg_files),
            "graphml_files": len(graphml),
            "mineru_enabled": self.enable_mineru,
            "extraction_model": self.extraction_model,
            "query_model": self.query_model,
            "embedding_dim": self._embedding_dim,
        }

    async def finalize(self):
        """Clean up storage connections."""
        try:
            await self.rag.finalize_storages()
        except Exception as e:
            self.logger.warning(f"Error during finalization: {e}")


# Backward-compatible alias
GraphRAGEngine = MultimodalGraphRAGEngine
