"""
GraphRAG API Server
FastAPI wrapper around the GraphRAG engine for Docker / ECS deployment.
"""

import os
import tempfile
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import json

import numpy as np
import networkx as nx
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

load_dotenv()

import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
from graphrag_engine import GraphRAGEngine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration from environment
# ---------------------------------------------------------------------------
WORKING_DIR = os.getenv("WORKING_DIR", "./lightrag_working")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EXTRACTION_MODEL = os.getenv("EXTRACTION_MODEL", "claude-haiku-4-5-20251001")
QUERY_MODEL = os.getenv("QUERY_MODEL", "claude-sonnet-4-20250514")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096"))
ENABLE_MINERU = os.getenv("ENABLE_MINERU", "false").lower() == "true"
PARSER_OUTPUT_DIR = os.getenv("PARSER_OUTPUT_DIR", "./parser_output")

# ---------------------------------------------------------------------------
# App lifespan — initialise engine once
# ---------------------------------------------------------------------------
engine: GraphRAGEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("Starting GraphRAG engine …")
    engine = GraphRAGEngine(
        working_dir=WORKING_DIR,
        embedding_model_name=EMBEDDING_MODEL,
        extraction_model=EXTRACTION_MODEL,
        query_model=QUERY_MODEL,
        max_tokens=MAX_TOKENS,
        enable_mineru=ENABLE_MINERU,
        parser_output_dir=PARSER_OUTPUT_DIR,
    )
    yield
    if engine:
        await engine.finalize()


app = FastAPI(
    title="GraphRAG API",
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str
    mode: str = "hybrid"
    multimodal_content: list[dict] | None = None


class QueryResponse(BaseModel):
    response: str | None
    query: str
    mode: str


class ContextRequest(BaseModel):
    query: str
    mode: str = "hybrid"
    top_k: int = 20
    chunk_top_k: int = 8


class ContextResponse(BaseModel):
    context: str | None
    query: str
    mode: str


# --- Graph CRUD models ---

class EntityCreate(BaseModel):
    entity_name: str
    entity_type: str = "Other"
    description: str = ""


class EntityUpdate(BaseModel):
    entity_name: str | None = None  # for renaming
    entity_type: str | None = None
    description: str | None = None


class RelationCreate(BaseModel):
    source_entity: str
    target_entity: str
    description: str = ""
    keywords: str = ""
    weight: float = 1.0


class RelationUpdate(BaseModel):
    description: str | None = None
    keywords: str | None = None
    weight: float | None = None


class MergeRequest(BaseModel):
    source_entities: list[str]
    target_entity: str
    description: str | None = None
    entity_type: str | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)):
    """Upload and ingest one or more documents (PDF, DOCX, TXT)."""
    if not engine:
        raise HTTPException(503, "Engine not ready")

    saved_paths: list[Path] = []
    tmp_dir = Path(tempfile.mkdtemp())

    try:
        for f in files:
            dest = tmp_dir / f.filename
            dest.write_bytes(await f.read())
            saved_paths.append(dest)

        results = await engine.ingest_files(saved_paths)
        return {"results": results}

    finally:
        for p in saved_paths:
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()


@app.get("/upload", response_class=HTMLResponse)
async def upload_ui():
    """Simple drag-and-drop file upload UI."""
    return HTMLResponse("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Upload — GraphRAG</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; font-family: -apple-system, BlinkMacSystemFont,
               'Segoe UI', Roboto, sans-serif; background: #0f0f1a; color: #e0e0e0; }
  .topnav { display: flex; align-items: center; gap: 0; background: #12121f;
    border-bottom: 1px solid #1e1e35; padding: 0 16px; height: 44px; }
  .topnav .brand { font-weight: 700; font-size: 14px; color: #9b59b6; margin-right: 24px;
    text-decoration: none; letter-spacing: -0.3px; }
  .topnav a { color: #888; text-decoration: none; font-size: 13px; font-weight: 500;
    padding: 10px 14px; border-bottom: 2px solid transparent; transition: all 0.15s; }
  .topnav a:hover { color: #e0e0e0; }
  .topnav a.active { color: #e0e0e0; border-bottom-color: #9b59b6; }
  .wrap { max-width: 640px; margin: 40px auto; padding: 0 24px; }
  h1 { font-size: 22px; font-weight: 600; margin-bottom: 8px; }
  .sub { color: #888; font-size: 14px; margin-bottom: 28px; }
  .drop {
    border: 2px dashed #444; border-radius: 12px; padding: 48px 24px;
    text-align: center; cursor: pointer; transition: all 0.2s;
    background: rgba(255,255,255,0.02);
  }
  .drop.over { border-color: #9b59b6; background: rgba(155,89,182,0.08); }
  .drop p { margin: 0 0 6px; font-size: 15px; }
  .drop .hint { color: #666; font-size: 13px; }
  input[type=file] { display: none; }
  .queue { margin-top: 20px; }
  .file-row {
    display: flex; align-items: center; gap: 12px;
    padding: 10px 14px; background: rgba(255,255,255,0.04);
    border-radius: 8px; margin-bottom: 8px; font-size: 14px;
  }
  .file-row .name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .file-row .size { color: #888; font-size: 12px; flex-shrink: 0; }
  .file-row .status { font-size: 12px; flex-shrink: 0; min-width: 80px; text-align: right; }
  .status.pending { color: #888; }
  .status.uploading { color: #f39c12; }
  .status.done { color: #2ecc71; }
  .status.error { color: #e74c3c; }
  .btn {
    display: inline-block; margin-top: 16px; padding: 10px 28px;
    background: #9b59b6; color: #fff; border: none; border-radius: 8px;
    font-size: 14px; font-weight: 600; cursor: pointer; transition: background 0.15s;
  }
  .btn:hover { background: #8e44ad; }
  .btn:disabled { background: #444; cursor: not-allowed; }
</style>
</head>
<body>
<nav class="topnav">
  <a href="/graph" class="brand">GraphRAG</a>
  <a href="/chat">Chat</a>
  <a href="/graph">Graph</a>
  <a href="/manage">Manage</a>
  <a href="/upload" class="active">Upload</a>
</nav>
<div class="wrap">
  <h1>Add to Knowledge Graph</h1>
  <p class="sub">Drop files to extract entities and relationships automatically.</p>

  <div class="drop" id="drop">
    <p>Drop files here or click to browse</p>
    <span class="hint">PDF, DOCX, TXT, MD, images (PNG, JPG, WebP)</span>
  </div>
  <input type="file" id="picker" multiple>

  <div class="queue" id="queue"></div>
  <button class="btn" id="go" style="display:none">Ingest files</button>

</div>
<script>
const drop = document.getElementById('drop');
const picker = document.getElementById('picker');
const queue = document.getElementById('queue');
const goBtn = document.getElementById('go');
let files = [];

function fmt(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1048576) return (bytes/1024).toFixed(1) + ' KB';
  return (bytes/1048576).toFixed(1) + ' MB';
}

function addFiles(newFiles) {
  for (const f of newFiles) {
    if (files.some(x => x.name === f.name && x.size === f.size)) continue;
    files.push(f);
  }
  render();
}

function render() {
  queue.innerHTML = '';
  files.forEach((f, i) => {
    const row = document.createElement('div');
    row.className = 'file-row';
    row.innerHTML = `<span class="name">${f.name}</span>
      <span class="size">${fmt(f.size)}</span>
      <span class="status pending" id="st-${i}">ready</span>`;
    queue.appendChild(row);
  });
  goBtn.style.display = files.length ? '' : 'none';
}

// drag-and-drop
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => {
  e.preventDefault(); drop.classList.remove('over');
  addFiles(e.dataTransfer.files);
});
drop.addEventListener('click', () => picker.click());
picker.addEventListener('change', () => { addFiles(picker.files); picker.value = ''; });

// upload
goBtn.addEventListener('click', async () => {
  goBtn.disabled = true;
  goBtn.textContent = 'Ingesting…';

  const fd = new FormData();
  files.forEach((f, i) => {
    fd.append('files', f);
    const st = document.getElementById('st-' + i);
    st.textContent = 'uploading';
    st.className = 'status uploading';
  });

  try {
    const resp = await fetch('/ingest', { method: 'POST', body: fd });
    const data = await resp.json();
    (data.results || []).forEach((r, i) => {
      const st = document.getElementById('st-' + i);
      if (r.status === 'success') {
        st.textContent = 'done';
        st.className = 'status done';
      } else {
        st.textContent = 'error';
        st.className = 'status error';
        st.title = r.error || '';
      }
    });
    goBtn.textContent = 'Done — ingest more?';
    files = [];
  } catch (err) {
    files.forEach((_, i) => {
      const st = document.getElementById('st-' + i);
      st.textContent = 'error';
      st.className = 'status error';
    });
    goBtn.textContent = 'Failed — retry?';
  }
  goBtn.disabled = false;
});
</script>
</body>
</html>""")


@app.get("/chat", response_class=HTMLResponse)
async def chat_ui():
    """Conversational chat interface for querying the knowledge graph."""
    return HTMLResponse("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Chat — GraphRAG</title>
<script src="//cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; font-family: -apple-system, BlinkMacSystemFont,
               'Segoe UI', Roboto, sans-serif; background: #0f0f1a; color: #e0e0e0; }
  .topnav { display: flex; align-items: center; gap: 0; background: #12121f;
    border-bottom: 1px solid #1e1e35; padding: 0 16px; height: 44px; }
  .topnav .brand { font-weight: 700; font-size: 14px; color: #9b59b6; margin-right: 24px;
    text-decoration: none; letter-spacing: -0.3px; }
  .topnav a { color: #888; text-decoration: none; font-size: 13px; font-weight: 500;
    padding: 10px 14px; border-bottom: 2px solid transparent; transition: all 0.15s; }
  .topnav a:hover { color: #e0e0e0; }
  .topnav a.active { color: #e0e0e0; border-bottom-color: #9b59b6; }

  .chat-container { display: flex; flex-direction: column; height: calc(100vh - 44px); }

  .messages { flex: 1; overflow-y: auto; padding: 24px 16px; }
  .messages-inner { max-width: 760px; margin: 0 auto; }

  /* empty state */
  .empty-state { display: flex; flex-direction: column; align-items: center;
    justify-content: center; height: 100%; color: #555; text-align: center; }
  .empty-state h2 { font-size: 20px; font-weight: 600; color: #888; margin: 0 0 8px; }
  .empty-state p { font-size: 14px; margin: 0 0 24px; }
  .suggestions { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; max-width: 520px; }
  .suggestion { background: #1a1a2e; border: 1px solid #2a2a45; border-radius: 8px;
    padding: 10px 16px; font-size: 13px; color: #bbb; cursor: pointer;
    transition: all 0.15s; text-align: left; }
  .suggestion:hover { border-color: #9b59b6; color: #e0e0e0; background: #1e1e35; }

  /* message bubbles */
  .msg { display: flex; gap: 12px; margin-bottom: 20px; }
  .msg.user { flex-direction: row-reverse; }
  .msg-avatar { width: 32px; height: 32px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 700; }
  .msg.user .msg-avatar { background: #9b59b6; color: #fff; }
  .msg.assistant .msg-avatar { background: #1a1a2e; border: 1px solid #333; color: #9b59b6; }
  .msg-body { max-width: 85%; }
  .msg.user .msg-body { text-align: right; }
  .msg-content { display: inline-block; padding: 12px 16px; border-radius: 12px;
    font-size: 14px; line-height: 1.6; text-align: left; }
  .msg.user .msg-content { background: #9b59b6; color: #fff; border-bottom-right-radius: 4px; }
  .msg.assistant .msg-content { background: #1a1a2e; border: 1px solid #222;
    border-bottom-left-radius: 4px; color: #e0e0e0; }
  .msg-meta { font-size: 11px; color: #555; margin-top: 4px; }
  .msg.user .msg-meta { text-align: right; }

  /* markdown in assistant messages */
  .msg.assistant .msg-content p { margin: 0 0 8px; }
  .msg.assistant .msg-content p:last-child { margin: 0; }
  .msg.assistant .msg-content ul, .msg.assistant .msg-content ol { margin: 4px 0 8px; padding-left: 20px; }
  .msg.assistant .msg-content li { margin: 2px 0; }
  .msg.assistant .msg-content code { background: rgba(255,255,255,0.08); padding: 1px 5px;
    border-radius: 3px; font-size: 13px; }
  .msg.assistant .msg-content pre { background: rgba(0,0,0,0.3); padding: 12px; border-radius: 6px;
    overflow-x: auto; margin: 8px 0; }
  .msg.assistant .msg-content pre code { background: none; padding: 0; }
  .msg.assistant .msg-content strong { color: #fff; }
  .msg.assistant .msg-content h1, .msg.assistant .msg-content h2,
  .msg.assistant .msg-content h3 { color: #fff; margin: 12px 0 6px; font-size: 15px; }
  .msg.assistant .msg-content blockquote { border-left: 3px solid #9b59b6; margin: 8px 0;
    padding: 4px 12px; color: #aaa; }
  .msg.assistant .msg-content table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 13px; }
  .msg.assistant .msg-content th, .msg.assistant .msg-content td {
    border: 1px solid #333; padding: 6px 10px; text-align: left; }
  .msg.assistant .msg-content th { background: rgba(255,255,255,0.05); color: #fff; }

  /* typing indicator */
  .typing { display: flex; gap: 4px; padding: 12px 16px; }
  .typing span { width: 8px; height: 8px; border-radius: 50%; background: #555;
    animation: blink 1.4s infinite both; }
  .typing span:nth-child(2) { animation-delay: 0.2s; }
  .typing span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes blink { 0%, 80%, 100% { opacity: 0.3; } 40% { opacity: 1; } }

  /* input bar */
  .input-bar { background: #12121f; border-top: 1px solid #1e1e35; padding: 12px 16px; }
  .input-inner { display: flex; gap: 10px; max-width: 760px; margin: 0 auto; align-items: flex-end; }
  .input-inner textarea { flex: 1; background: #1a1a2e; border: 1px solid #333; border-radius: 10px;
    color: #e0e0e0; padding: 10px 14px; font-size: 14px; font-family: inherit; resize: none;
    min-height: 42px; max-height: 120px; outline: none; line-height: 1.4;
    transition: border-color 0.15s; overflow-y: auto; }
  .input-inner textarea:focus { border-color: #9b59b6; }
  .input-inner textarea::placeholder { color: #555; }
  .input-controls { display: flex; flex-direction: column; gap: 6px; align-items: flex-end; }
  .input-controls select { background: #1a1a2e; border: 1px solid #333; border-radius: 6px;
    color: #888; padding: 4px 8px; font-size: 11px; cursor: pointer; }
  .input-controls select:focus { outline: none; border-color: #9b59b6; }
  .send-btn { background: #9b59b6; color: #fff; border: none; border-radius: 8px;
    width: 42px; height: 42px; cursor: pointer; font-size: 18px; display: flex;
    align-items: center; justify-content: center; transition: background 0.15s; flex-shrink: 0; }
  .send-btn:hover { background: #8e44ad; }
  .send-btn:disabled { background: #333; cursor: not-allowed; }

  /* error */
  .msg-error { color: #e74c3c; font-size: 13px; margin-top: 4px; }
</style>
</head>
<body>
<nav class="topnav">
  <a href="/graph" class="brand">GraphRAG</a>
  <a href="/chat" class="active">Chat</a>
  <a href="/graph">Graph</a>
  <a href="/manage">Manage</a>
  <a href="/upload">Upload</a>
</nav>

<div class="chat-container">
  <div class="messages" id="messages">
    <div class="messages-inner" id="messages-inner">
      <div class="empty-state" id="empty-state">
        <h2>Ask your knowledge graph</h2>
        <p>Query entities, relationships, and documents using natural language.</p>
        <div class="suggestions">
          <div class="suggestion" onclick="askSuggestion(this)">What's the full service history for 42 Oak Street?</div>
          <div class="suggestion" onclick="askSuggestion(this)">Which technicians are certified to work on Carrier equipment?</div>
          <div class="suggestion" onclick="askSuggestion(this)">What equipment has had recurring issues this quarter?</div>
          <div class="suggestion" onclick="askSuggestion(this)">Give me a summary of customer Dave Martinez and all his properties.</div>
        </div>
      </div>
    </div>
  </div>

  <div class="input-bar">
    <div class="input-inner">
      <textarea id="input" rows="1" placeholder="Ask a question about your knowledge graph..."
        onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <div class="input-controls">
        <select id="mode" title="Query mode">
          <option value="hybrid">hybrid</option>
          <option value="local">local</option>
          <option value="global">global</option>
          <option value="naive">naive</option>
          <option value="mix">mix</option>
        </select>
        <button class="send-btn" id="send-btn" onclick="sendMessage()" title="Send">&#x27A4;</button>
      </div>
    </div>
  </div>
</div>

<script>
const messagesEl = document.getElementById('messages');
const innerEl = document.getElementById('messages-inner');
const emptyEl = document.getElementById('empty-state');
const inputEl = document.getElementById('input');
const sendBtn = document.getElementById('send-btn');
const modeEl = document.getElementById('mode');
let isLoading = false;

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function askSuggestion(el) {
  inputEl.value = el.textContent;
  sendMessage();
}

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function appendMessage(role, content, mode) {
  if (emptyEl) emptyEl.remove();

  const div = document.createElement('div');
  div.className = 'msg ' + role;

  const avatar = document.createElement('div');
  avatar.className = 'msg-avatar';
  avatar.textContent = role === 'user' ? 'Y' : 'G';

  const body = document.createElement('div');
  body.className = 'msg-body';

  const bubble = document.createElement('div');
  bubble.className = 'msg-content';
  if (role === 'assistant') {
    bubble.innerHTML = marked.parse(content);
  } else {
    bubble.textContent = content;
  }

  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  const now = new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
  meta.textContent = role === 'assistant' ? `${now} · ${mode} mode` : now;

  body.appendChild(bubble);
  body.appendChild(meta);
  div.appendChild(avatar);
  div.appendChild(body);
  innerEl.appendChild(div);
  scrollToBottom();
  return div;
}

function showTyping() {
  if (emptyEl) emptyEl.remove();
  const div = document.createElement('div');
  div.className = 'msg assistant';
  div.id = 'typing-msg';
  div.innerHTML = `<div class="msg-avatar">G</div>
    <div class="msg-body"><div class="msg-content">
      <div class="typing"><span></span><span></span><span></span></div>
    </div></div>`;
  innerEl.appendChild(div);
  scrollToBottom();
}

function removeTyping() {
  const t = document.getElementById('typing-msg');
  if (t) t.remove();
}

async function sendMessage() {
  if (isLoading) return;
  const q = inputEl.value.trim();
  if (!q) return;

  const mode = modeEl.value;
  inputEl.value = '';
  inputEl.style.height = 'auto';
  isLoading = true;
  sendBtn.disabled = true;

  appendMessage('user', q);
  showTyping();

  try {
    const resp = await fetch('/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q, mode: mode }),
    });

    removeTyping();

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      const errDiv = appendMessage('assistant', 'Sorry, something went wrong.', mode);
      const errMsg = document.createElement('div');
      errMsg.className = 'msg-error';
      errMsg.textContent = err.detail || `Error ${resp.status}`;
      errDiv.querySelector('.msg-body').appendChild(errMsg);
    } else {
      const data = await resp.json();
      appendMessage('assistant', data.response || 'No response generated.', mode);
    }
  } catch (err) {
    removeTyping();
    const errDiv = appendMessage('assistant', 'Failed to reach the server.', modeEl.value);
    const errMsg = document.createElement('div');
    errMsg.className = 'msg-error';
    errMsg.textContent = err.message;
    errDiv.querySelector('.msg-body').appendChild(errMsg);
  }

  isLoading = false;
  sendBtn.disabled = false;
  inputEl.focus();
}

// configure marked
marked.setOptions({ breaks: true, gfm: true });

// autofocus
inputEl.focus();
</script>
</body>
</html>""")


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Query the knowledge graph."""
    if not engine:
        raise HTTPException(503, "Engine not ready")

    result = await engine.query(req.query, mode=req.mode, multimodal_content=req.multimodal_content)
    if "error" in result:
        raise HTTPException(500, result["error"])

    return QueryResponse(
        response=result.get("response"),
        query=result["query"],
        mode=result["mode"],
    )


@app.post("/context", response_model=ContextResponse)
async def retrieve_context(req: ContextRequest):
    """Retrieve raw context (entities, relationships, text chunks) without LLM synthesis.

    Use this endpoint when integrating with an external chat AI that will do
    its own reasoning over the retrieved context. Skips the LLM generation
    step entirely — faster, cheaper, no redundant synthesis.
    """
    if not engine:
        raise HTTPException(503, "Engine not ready")

    result = await engine.query(
        req.query,
        mode=req.mode,
        only_context=True,
        top_k=req.top_k,
        chunk_top_k=req.chunk_top_k,
    )
    if "error" in result:
        raise HTTPException(500, result["error"])

    return ContextResponse(
        context=result.get("response"),
        query=result["query"],
        mode=result["mode"],
    )


@app.get("/stats")
async def stats():
    """Return graph statistics."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    return await engine.get_stats()


# ---------------------------------------------------------------------------
# Graph management UI
# ---------------------------------------------------------------------------

@app.get("/manage", response_class=HTMLResponse)
async def manage_ui():
    """Table-based entity/relation management UI with inline editing."""
    return HTMLResponse("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Manage — GraphRAG</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  html, body { margin: 0; min-height: 100%; font-family: -apple-system, BlinkMacSystemFont,
               'Segoe UI', Roboto, sans-serif; background: #0f0f1a; color: #e0e0e0; }
  .topnav { display: flex; align-items: center; gap: 0; background: #12121f;
    border-bottom: 1px solid #1e1e35; padding: 0 16px; height: 44px; }
  .topnav .brand { font-weight: 700; font-size: 14px; color: #9b59b6; margin-right: 24px;
    text-decoration: none; letter-spacing: -0.3px; }
  .topnav a { color: #888; text-decoration: none; font-size: 13px; font-weight: 500;
    padding: 10px 14px; border-bottom: 2px solid transparent; transition: all 0.15s; }
  .topnav a:hover { color: #e0e0e0; }
  .topnav a.active { color: #e0e0e0; border-bottom-color: #9b59b6; }
  .wrap { max-width: 1100px; margin: 0 auto; padding: 24px; }
  h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; }
  .sub { color: #888; font-size: 13px; margin-bottom: 20px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 20px; flex-wrap: wrap; align-items: center; }
  .tabs button { background: #1a1a2e; color: #ccc; border: 1px solid #333; border-radius: 6px;
    padding: 6px 14px; font-size: 13px; cursor: pointer; text-decoration: none; }
  .tabs button:hover { background: #252540; color: #fff; }
  .tabs .active { background: #9b59b6; color: #fff; border-color: #9b59b6; }
  .spacer { flex: 1; }
  .search { background: #1a1a2e; border: 1px solid #333; border-radius: 6px; color: #e0e0e0;
    padding: 6px 12px; font-size: 13px; width: 220px; }
  .search::placeholder { color: #555; }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; padding: 8px 10px; color: #888; font-weight: 500; border-bottom: 1px solid #222;
    position: sticky; top: 0; background: #0f0f1a; cursor: pointer; user-select: none; }
  th:hover { color: #ccc; }
  td { padding: 7px 10px; border-bottom: 1px solid rgba(255,255,255,0.04); vertical-align: top; }
  tr:hover { background: rgba(255,255,255,0.03); }
  .type-badge { display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: 11px;
    font-weight: 600; color: #fff; }
  .desc { max-width: 400px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #aaa; }
  .deg { color: #888; text-align: center; }
  .actions { white-space: nowrap; }
  .actions button { background: none; border: none; color: #888; cursor: pointer; font-size: 13px;
    padding: 2px 6px; border-radius: 4px; }
  .actions button:hover { background: rgba(255,255,255,0.08); color: #fff; }
  .actions .del:hover { color: #e74c3c; }

  /* modal */
  .modal-bg { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.6);
    z-index: 100; align-items: center; justify-content: center; }
  .modal-bg.open { display: flex; }
  .modal { background: #1a1a2e; border-radius: 12px; padding: 24px; width: 480px; max-width: 90vw;
    max-height: 80vh; overflow-y: auto; }
  .modal h2 { margin: 0 0 16px; font-size: 18px; }
  .modal label { display: block; color: #888; font-size: 12px; margin: 10px 0 4px; }
  .modal input, .modal select, .modal textarea { width: 100%; background: #12121f; border: 1px solid #333;
    border-radius: 6px; color: #e0e0e0; padding: 8px 10px; font-size: 13px; font-family: inherit; }
  .modal textarea { resize: vertical; min-height: 60px; }
  .modal .btn-row { display: flex; gap: 8px; margin-top: 18px; justify-content: flex-end; }
  .modal .btn { padding: 8px 20px; border-radius: 6px; border: none; font-size: 13px;
    font-weight: 600; cursor: pointer; }
  .modal .btn-primary { background: #9b59b6; color: #fff; }
  .modal .btn-primary:hover { background: #8e44ad; }
  .modal .btn-danger { background: #c0392b; color: #fff; }
  .modal .btn-danger:hover { background: #a93226; }
  .modal .btn-cancel { background: #333; color: #ccc; }
  .modal .btn-cancel:hover { background: #444; }

  /* duplicates panel */
  .dup-list { margin-top: 8px; }
  .dup-row { display: flex; align-items: center; gap: 10px; padding: 8px 12px;
    background: rgba(255,255,255,0.03); border-radius: 6px; margin-bottom: 6px; font-size: 13px; }
  .dup-row .sim { color: #f39c12; font-weight: 600; min-width: 50px; }
  .dup-row .names { flex: 1; }
  .dup-row .merge-btn { background: #9b59b6; color: #fff; border: none; border-radius: 4px;
    padding: 3px 10px; font-size: 12px; cursor: pointer; }
  .dup-row .merge-btn:hover { background: #8e44ad; }

  .toast { position: fixed; bottom: 20px; right: 20px; background: #2ecc71; color: #fff;
    padding: 10px 20px; border-radius: 8px; font-size: 13px; z-index: 200;
    transition: opacity 0.3s; opacity: 0; pointer-events: none; }
  .toast.show { opacity: 1; }
  .toast.error { background: #e74c3c; }

  .count { color: #666; font-size: 12px; margin-left: 8px; }
  .empty { color: #555; text-align: center; padding: 40px; font-size: 14px; }
</style>
</head>
<body>
<nav class="topnav">
  <a href="/graph" class="brand">GraphRAG</a>
  <a href="/chat">Chat</a>
  <a href="/graph">Graph</a>
  <a href="/manage" class="active">Manage</a>
  <a href="/upload">Upload</a>
</nav>
<div class="wrap">
  <h1>Knowledge Graph Manager</h1>
  <p class="sub">Browse, edit, merge, and prune entities and relationships.</p>

  <div class="tabs">
    <button class="active" id="tab-entities" onclick="switchTab('entities')">Entities</button>
    <button id="tab-relations" onclick="switchTab('relations')">Relations</button>
    <button id="tab-duplicates" onclick="switchTab('duplicates')">Duplicates</button>
    <span class="spacer"></span>
    <input class="search" id="search" placeholder="Filter..." oninput="applyFilter()">
    <button onclick="openCreateModal()">+ New entity</button>
  </div>

  <div id="content"></div>
</div>

<!-- Edit/Create modal -->
<div class="modal-bg" id="modal-bg" onclick="if(event.target===this)closeModal()">
  <div class="modal" id="modal"></div>
</div>

<div class="toast" id="toast"></div>

<script>
const TYPE_COLORS = {
  customer:'#3498db', property:'#f39c12', technician:'#e74c3c',
  equipment:'#2ecc71', service:'#9b59b6', part:'#1abc9c', other:'#95a5a6'
};
let allNodes = [], allLinks = [], currentTab = 'entities';
let sortCol = 'label', sortDir = 1;

// --- data ---
async function loadData() {
  const resp = await fetch('/graph/data');
  const data = await resp.json();
  allNodes = data.nodes || [];
  allLinks = data.links || [];
  render();
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tabs button[id^=tab]').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + tab).classList.add('active');
  sortCol = tab === 'relations' ? 'source' : 'label';
  sortDir = 1;
  render();
}

function applyFilter() { render(); }

function render() {
  const q = document.getElementById('search').value.toLowerCase();
  if (currentTab === 'entities') renderEntities(q);
  else if (currentTab === 'relations') renderRelations(q);
  else renderDuplicates();
}

// --- entities table ---
function renderEntities(q) {
  let rows = allNodes.map(n => ({
    id: n.id, label: n.label || n.id, type: (n.type||'other').toLowerCase(),
    desc: n.description || '', degree: n.degree || 0, color: n.color || '#95a5a6'
  }));
  if (q) rows = rows.filter(r => r.label.toLowerCase().includes(q) || r.type.includes(q) || r.desc.toLowerCase().includes(q));
  rows.sort((a,b) => {
    let va = a[sortCol], vb = b[sortCol];
    if (typeof va === 'string') return va.localeCompare(vb) * sortDir;
    return (va - vb) * sortDir;
  });
  const arrow = s => sortCol === s ? (sortDir === 1 ? ' ▲' : ' ▼') : '';
  let html = `<table><thead><tr>
    <th onclick="setSort('label')">Name${arrow('label')}</th>
    <th onclick="setSort('type')" style="width:100px">Type${arrow('type')}</th>
    <th onclick="setSort('desc')">Description${arrow('desc')}</th>
    <th onclick="setSort('degree')" style="width:60px;text-align:center">Edges${arrow('degree')}</th>
    <th style="width:80px"></th>
  </tr></thead><tbody>`;
  if (rows.length === 0) {
    html += `<tr><td colspan="5" class="empty">No entities found</td></tr>`;
  }
  rows.forEach(r => {
    const c = TYPE_COLORS[r.type] || '#95a5a6';
    html += `<tr>
      <td><strong>${esc(r.label)}</strong></td>
      <td><span class="type-badge" style="background:${c}">${esc(r.type)}</span></td>
      <td class="desc" title="${esc(r.desc)}">${esc(r.desc)}</td>
      <td class="deg">${r.degree}</td>
      <td class="actions">
        <button title="Edit" onclick='editEntity(${JSON.stringify(r.id)})'>✎</button>
        <button title="Delete" class="del" onclick='deleteEntity(${JSON.stringify(r.id)})'>✕</button>
      </td>
    </tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById('content').innerHTML = html + `<span class="count">${rows.length} entities</span>`;
}

// --- relations table ---
function renderRelations(q) {
  let rows = allLinks.map(l => {
    const src = typeof l.source === 'object' ? l.source.id : l.source;
    const tgt = typeof l.target === 'object' ? l.target.id : l.target;
    return { source: src, target: tgt, keywords: l.keywords||'', desc: l.description||'', weight: l.weight||1 };
  });
  if (q) rows = rows.filter(r => r.source.toLowerCase().includes(q) || r.target.toLowerCase().includes(q)
    || r.keywords.toLowerCase().includes(q) || r.desc.toLowerCase().includes(q));
  rows.sort((a,b) => {
    let va = a[sortCol], vb = b[sortCol];
    if (typeof va === 'string') return va.localeCompare(vb) * sortDir;
    return (va - vb) * sortDir;
  });
  const arrow = s => sortCol === s ? (sortDir === 1 ? ' ▲' : ' ▼') : '';
  let html = `<table><thead><tr>
    <th onclick="setSort('source')">Source${arrow('source')}</th>
    <th onclick="setSort('target')">Target${arrow('target')}</th>
    <th onclick="setSort('keywords')">Keywords${arrow('keywords')}</th>
    <th onclick="setSort('desc')">Description${arrow('desc')}</th>
    <th style="width:80px"></th>
  </tr></thead><tbody>`;
  if (rows.length === 0) {
    html += `<tr><td colspan="5" class="empty">No relations found</td></tr>`;
  }
  rows.forEach(r => {
    html += `<tr>
      <td>${esc(r.source)}</td>
      <td>${esc(r.target)}</td>
      <td>${esc(r.keywords)}</td>
      <td class="desc" title="${esc(r.desc)}">${esc(r.desc)}</td>
      <td class="actions">
        <button title="Edit" onclick='editRelation(${JSON.stringify(r.source)},${JSON.stringify(r.target)})'>✎</button>
        <button title="Delete" class="del" onclick='deleteRelation(${JSON.stringify(r.source)},${JSON.stringify(r.target)})'>✕</button>
      </td>
    </tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById('content').innerHTML = html + `<span class="count">${rows.length} relations</span>`;
}

// --- duplicates ---
async function renderDuplicates() {
  document.getElementById('content').innerHTML = '<p style="color:#888">Scanning for duplicates...</p>';
  const resp = await fetch('/entities/duplicates/detect?threshold=0.82&limit=40');
  const data = await resp.json();
  const dups = data.duplicates || [];
  if (dups.length === 0) {
    document.getElementById('content').innerHTML = '<p class="empty">No duplicates found above threshold.</p>';
    return;
  }
  let html = `<div class="dup-list">`;
  dups.forEach(d => {
    html += `<div class="dup-row">
      <span class="sim">${(d.similarity * 100).toFixed(1)}%</span>
      <span class="names"><strong>${esc(d.entity_a)}</strong> <span style="color:#555">↔</span> <strong>${esc(d.entity_b)}</strong>
        <span style="color:#666;font-size:11px;margin-left:6px">${esc(d.type_a)}</span></span>
      <button class="merge-btn" onclick='promptMerge(${JSON.stringify(d.entity_a)},${JSON.stringify(d.entity_b)})'>Merge</button>
    </div>`;
  });
  html += `</div><span class="count">${dups.length} candidates from ${data.total_entities} entities</span>`;
  document.getElementById('content').innerHTML = html;
}

// --- sorting ---
function setSort(col) {
  if (sortCol === col) sortDir *= -1;
  else { sortCol = col; sortDir = 1; }
  render();
}

// --- modals ---
function closeModal() { document.getElementById('modal-bg').classList.remove('open'); }

function openCreateModal() {
  document.getElementById('modal').innerHTML = `
    <h2>Create Entity</h2>
    <label>Name</label><input id="m-name" placeholder="Entity name">
    <label>Type</label>
    <select id="m-type">
      <option>Customer</option><option>Property</option><option>Technician</option>
      <option>Equipment</option><option>Service</option><option>Part</option><option>Other</option>
    </select>
    <label>Description</label><textarea id="m-desc" placeholder="Optional description"></textarea>
    <div class="btn-row">
      <button class="btn btn-cancel" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="submitCreate()">Create</button>
    </div>`;
  document.getElementById('modal-bg').classList.add('open');
}

async function submitCreate() {
  const name = document.getElementById('m-name').value.trim();
  if (!name) return;
  const body = { entity_name: name, entity_type: document.getElementById('m-type').value,
    description: document.getElementById('m-desc').value };
  const resp = await fetch('/entities', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
  if (resp.ok) { toast('Created: ' + name); closeModal(); await loadData(); }
  else { const e = await resp.json(); toast(e.detail || 'Error', true); }
}

async function editEntity(id) {
  const resp = await fetch('/entities/' + encodeURIComponent(id));
  if (!resp.ok) { toast('Not found', true); return; }
  const data = await resp.json();
  const e = data.entity;
  document.getElementById('modal').innerHTML = `
    <h2>Edit Entity</h2>
    <label>Name</label><input id="m-name" value="${esc(e.entity_name || id)}">
    <label>Type</label>
    <select id="m-type">
      ${['Customer','Property','Technician','Equipment','Service','Part','Other'].map(t =>
        `<option${(e.entity_type||'').toLowerCase()===t.toLowerCase()?' selected':''}>${t}</option>`).join('')}
    </select>
    <label>Description</label><textarea id="m-desc">${esc((e.description||'').split('<SEP>')[0])}</textarea>
    <div class="btn-row">
      <button class="btn btn-cancel" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" onclick="deleteEntity('${esc(id)}');closeModal()">Delete</button>
      <button class="btn btn-primary" onclick="submitEdit('${esc(id)}')">Save</button>
    </div>`;
  document.getElementById('modal-bg').classList.add('open');
}

async function submitEdit(origId) {
  const updated = {};
  const name = document.getElementById('m-name').value.trim();
  const type = document.getElementById('m-type').value;
  const desc = document.getElementById('m-desc').value;
  if (name && name !== origId) updated.entity_name = name;
  if (type) updated.entity_type = type;
  if (desc !== undefined) updated.description = desc;
  if (Object.keys(updated).length === 0) { closeModal(); return; }
  const resp = await fetch('/entities/' + encodeURIComponent(origId),
    { method:'PATCH', headers:{'Content-Type':'application/json'}, body: JSON.stringify(updated) });
  if (resp.ok) { toast('Updated: ' + (updated.entity_name || origId)); closeModal(); await loadData(); }
  else { const e = await resp.json(); toast(e.detail || 'Error', true); }
}

async function deleteEntity(id) {
  if (!confirm('Delete entity "' + id + '" and all its relations?')) return;
  const resp = await fetch('/entities/' + encodeURIComponent(id), { method:'DELETE' });
  if (resp.ok) { toast('Deleted: ' + id); await loadData(); }
  else { const e = await resp.json(); toast(e.detail || 'Error', true); }
}

async function editRelation(src, tgt) {
  document.getElementById('modal').innerHTML = `
    <h2>Edit Relation</h2>
    <p style="color:#888;font-size:13px">${esc(src)} ↔ ${esc(tgt)}</p>
    <label>Keywords</label><input id="m-kw" value="${esc(allLinks.find(l=>(l.source===src||l.source?.id===src)&&(l.target===tgt||l.target?.id===tgt))?.keywords||'')}">
    <label>Description</label><textarea id="m-desc">${esc(allLinks.find(l=>(l.source===src||l.source?.id===src)&&(l.target===tgt||l.target?.id===tgt))?.description||'')}</textarea>
    <div class="btn-row">
      <button class="btn btn-cancel" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" onclick="deleteRelation('${esc(src)}','${esc(tgt)}');closeModal()">Delete</button>
      <button class="btn btn-primary" onclick="submitRelEdit('${esc(src)}','${esc(tgt)}')">Save</button>
    </div>`;
  document.getElementById('modal-bg').classList.add('open');
}

async function submitRelEdit(src, tgt) {
  const updated = {};
  const kw = document.getElementById('m-kw').value;
  const desc = document.getElementById('m-desc').value;
  if (kw) updated.keywords = kw;
  if (desc) updated.description = desc;
  const resp = await fetch('/relations/' + encodeURIComponent(src) + '/' + encodeURIComponent(tgt),
    { method:'PATCH', headers:{'Content-Type':'application/json'}, body: JSON.stringify(updated) });
  if (resp.ok) { toast('Updated relation'); closeModal(); await loadData(); }
  else { const e = await resp.json(); toast(e.detail || 'Error', true); }
}

async function deleteRelation(src, tgt) {
  if (!confirm('Delete relation between "' + src + '" and "' + tgt + '"?')) return;
  const resp = await fetch('/relations/' + encodeURIComponent(src) + '/' + encodeURIComponent(tgt), { method:'DELETE' });
  if (resp.ok) { toast('Deleted relation'); await loadData(); }
  else { const e = await resp.json(); toast(e.detail || 'Error', true); }
}

function promptMerge(a, b) {
  document.getElementById('modal').innerHTML = `
    <h2>Merge Entities</h2>
    <p style="color:#888;font-size:13px">Merge into one entity. The target keeps all relations from both.</p>
    <label>Keep as target</label>
    <select id="m-target">
      <option value="${esc(a)}">${esc(a)}</option>
      <option value="${esc(b)}">${esc(b)}</option>
    </select>
    <label>Entity type (optional override)</label>
    <select id="m-type">
      <option value="">Keep existing</option>
      <option>Customer</option><option>Property</option><option>Technician</option>
      <option>Equipment</option><option>Service</option><option>Part</option>
    </select>
    <div class="btn-row">
      <button class="btn btn-cancel" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="submitMerge('${esc(a)}','${esc(b)}')">Merge</button>
    </div>`;
  document.getElementById('modal-bg').classList.add('open');
}

async function submitMerge(a, b) {
  const target = document.getElementById('m-target').value;
  const source = target === a ? b : a;
  const body = { source_entities: [source], target_entity: target };
  const mtype = document.getElementById('m-type').value;
  if (mtype) body.entity_type = mtype;
  const resp = await fetch('/entities/merge', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
  if (resp.ok) { toast('Merged → ' + target); closeModal(); await loadData(); if(currentTab==='duplicates') renderDuplicates(); }
  else { const e = await resp.json(); toast(e.detail || 'Error', true); }
}

// --- utils ---
function esc(s) { if (!s) return ''; const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
function toast(msg, isErr) {
  const t = document.getElementById('toast');
  t.textContent = msg; t.className = 'toast show' + (isErr ? ' error' : '');
  setTimeout(() => t.className = 'toast', 2500);
}

// --- init ---
loadData();
</script>
</body>
</html>""")


# ---------------------------------------------------------------------------
# Graph CRUD endpoints
# ---------------------------------------------------------------------------

@app.post("/entities")
async def create_entity(req: EntityCreate):
    """Create a new entity in the knowledge graph."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    await engine._ensure_init()
    try:
        result = await engine._lightrag.acreate_entity(
            entity_name=req.entity_name,
            entity_data={
                "entity_type": req.entity_type,
                "description": req.description,
                "source_id": "manual",
                "file_path": "manual",
            },
        )
        return {"status": "created", "entity": result}
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/entities/{entity_name}")
async def get_entity(entity_name: str):
    """Get details for a single entity."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    await engine._ensure_init()
    node = await engine._lightrag.chunk_entity_relation_graph.get_node(entity_name)
    if node is None:
        raise HTTPException(404, f"Entity '{entity_name}' not found")
    edges = await engine._lightrag.chunk_entity_relation_graph.get_node_edges(entity_name)
    return {"entity": {**node, "entity_name": entity_name}, "edges": edges or []}


@app.patch("/entities/{entity_name}")
async def update_entity(entity_name: str, req: EntityUpdate):
    """Update an existing entity (rename, change type, edit description)."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    await engine._ensure_init()
    updated_data = {k: v for k, v in req.model_dump().items() if v is not None}
    if not updated_data:
        raise HTTPException(400, "No fields to update")
    try:
        result = await engine._lightrag.aedit_entity(
            entity_name=entity_name,
            updated_data=updated_data,
        )
        return {"status": "updated", "entity": result}
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.delete("/entities/{entity_name}")
async def delete_entity(entity_name: str):
    """Delete an entity and all its relations."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    await engine._ensure_init()
    result = await engine._lightrag.adelete_by_entity(entity_name)
    if result.status == "not_found":
        raise HTTPException(404, result.message)
    return {"status": result.status, "message": result.message}


@app.post("/entities/merge")
async def merge_entities(req: MergeRequest):
    """Merge multiple source entities into a target entity."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    await engine._ensure_init()
    target_data = {}
    if req.description:
        target_data["description"] = req.description
    if req.entity_type:
        target_data["entity_type"] = req.entity_type
    try:
        result = await engine._lightrag.amerge_entities(
            source_entities=req.source_entities,
            target_entity=req.target_entity,
            target_entity_data=target_data or None,
        )
        return {"status": "merged", "entity": result}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/relations")
async def create_relation(req: RelationCreate):
    """Create a new relation between two existing entities."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    await engine._ensure_init()
    try:
        result = await engine._lightrag.acreate_relation(
            source_entity=req.source_entity,
            target_entity=req.target_entity,
            relation_data={
                "description": req.description,
                "keywords": req.keywords,
                "weight": req.weight,
                "source_id": "manual",
                "file_path": "manual",
            },
        )
        return {"status": "created", "relation": result}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.patch("/relations/{source_entity}/{target_entity}")
async def update_relation(source_entity: str, target_entity: str, req: RelationUpdate):
    """Update an existing relation."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    await engine._ensure_init()
    updated_data = {k: v for k, v in req.model_dump().items() if v is not None}
    if not updated_data:
        raise HTTPException(400, "No fields to update")
    try:
        result = await engine._lightrag.aedit_relation(
            source_entity=source_entity,
            target_entity=target_entity,
            updated_data=updated_data,
        )
        return {"status": "updated", "relation": result}
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.delete("/relations/{source_entity}/{target_entity}")
async def delete_relation(source_entity: str, target_entity: str):
    """Delete a relation between two entities."""
    if not engine:
        raise HTTPException(503, "Engine not ready")
    await engine._ensure_init()
    result = await engine._lightrag.adelete_by_relation(source_entity, target_entity)
    if result.status == "not_found":
        raise HTTPException(404, result.message)
    return {"status": result.status, "message": result.message}


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------

@app.get("/entities/duplicates/detect")
async def detect_duplicates(threshold: float = 0.85, limit: int = 20):
    """Find candidate duplicate entities using embedding similarity.

    Returns pairs of entities whose names are semantically similar,
    sorted by similarity score descending. These are suggestions for
    human review — not automatic merges.
    """
    if not engine:
        raise HTTPException(503, "Engine not ready")

    graphml_path = Path(WORKING_DIR) / "graph_chunk_entity_relation.graphml"
    if not graphml_path.exists():
        return {"duplicates": []}

    G = nx.read_graphml(str(graphml_path))
    entity_names = list(G.nodes())

    if len(entity_names) < 2:
        return {"duplicates": []}

    # Compute embeddings for all entity names
    embeddings = engine._st_model.encode(entity_names, convert_to_numpy=True)

    # Normalize for cosine similarity via dot product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normalized = embeddings / norms

    # Compute pairwise similarities (upper triangle only)
    candidates = []
    for i in range(len(entity_names)):
        for j in range(i + 1, len(entity_names)):
            sim = float(np.dot(normalized[i], normalized[j]))
            if sim >= threshold:
                node_i = G.nodes[entity_names[i]]
                node_j = G.nodes[entity_names[j]]
                candidates.append({
                    "entity_a": entity_names[i],
                    "entity_b": entity_names[j],
                    "similarity": round(sim, 4),
                    "type_a": node_i.get("entity_type", ""),
                    "type_b": node_j.get("entity_type", ""),
                })

    # Sort by similarity descending, cap at limit
    candidates.sort(key=lambda x: x["similarity"], reverse=True)
    return {"duplicates": candidates[:limit], "total_entities": len(entity_names)}


def _build_graph_data() -> dict | None:
    """Read GraphML and return {nodes, links} for force-graph."""
    graphml_path = Path(WORKING_DIR) / "graph_chunk_entity_relation.graphml"
    if not graphml_path.exists():
        return None

    G = nx.read_graphml(str(graphml_path))

    type_colors = {
        "customer": "#3498db",
        "property": "#f39c12",
        "technician": "#e74c3c",
        "equipment": "#2ecc71",
        "service": "#9b59b6",
        "part": "#1abc9c",
        "other": "#95a5a6",
    }

    nodes = []
    for node_id, data in G.nodes(data=True):
        entity_type = data.get("entity_type", "").lower()
        degree = G.degree(node_id)
        nodes.append({
            "id": node_id,
            "label": data.get("label", node_id),
            "type": entity_type,
            "description": data.get("description", ""),
            "color": type_colors.get(entity_type, "#7f8c8d"),
            "degree": degree,
            "val": 2 + degree * 1.5,
        })

    links = []
    for src, dst, data in G.edges(data=True):
        links.append({
            "source": src,
            "target": dst,
            "keywords": data.get("label", "") or data.get("keywords", ""),
            "description": data.get("description", ""),
            "weight": float(data.get("weight", 1)),
        })

    return {"nodes": nodes, "links": links}


@app.get("/graph/data")
async def graph_data():
    """Return graph nodes and links as JSON."""
    data = _build_graph_data()
    if data is None:
        return JSONResponse({"nodes": [], "links": []})
    return JSONResponse(data)


@app.get("/graph", response_class=HTMLResponse)
async def graph_visualization():
    """Serve an interactive force-directed graph visualization."""
    data = _build_graph_data()
    if data is None:
        return HTMLResponse("<h3>No graph data yet. Ingest some documents first.</h3>")

    graph_json = json.dumps(data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GraphRAG Knowledge Graph</title>
<script src="//cdn.jsdelivr.net/npm/d3-force-3d"></script>
<script src="//cdn.jsdelivr.net/npm/3d-force-graph"></script>
<script src="//cdn.jsdelivr.net/npm/force-graph"></script>
<script src="//cdn.jsdelivr.net/npm/three/build/three.min.js"></script>
<script src="//cdn.jsdelivr.net/npm/three/examples/js/renderers/CSS2DRenderer.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; height: 100%; overflow: hidden;
               background: #0f0f1a; font-family: -apple-system, BlinkMacSystemFont,
               'Segoe UI', Roboto, sans-serif; color: #e0e0e0; }}
  .topnav {{ display: flex; align-items: center; gap: 0; background: rgba(18,18,31,0.92);
    border-bottom: 1px solid #1e1e35; padding: 0 16px; height: 44px;
    position: fixed; top: 0; left: 0; right: 0; z-index: 30; backdrop-filter: blur(8px); }}
  .topnav .brand {{ font-weight: 700; font-size: 14px; color: #9b59b6; margin-right: 24px;
    text-decoration: none; letter-spacing: -0.3px; }}
  .topnav a {{ color: #888; text-decoration: none; font-size: 13px; font-weight: 500;
    padding: 10px 14px; border-bottom: 2px solid transparent; transition: all 0.15s; }}
  .topnav a:hover {{ color: #e0e0e0; }}
  .topnav a.active {{ color: #e0e0e0; border-bottom-color: #9b59b6; }}
  #graph {{ width: 100vw; height: 100vh; padding-top: 44px; }}

  /* legend */
  #legend {{ position: fixed; top: 60px; left: 16px; background: rgba(20,20,40,0.85);
             padding: 12px 16px; border-radius: 8px; font-size: 13px;
             backdrop-filter: blur(8px); z-index: 10; }}
  #legend h3 {{ margin: 0 0 8px; font-size: 14px; color: #fff; }}
  .legend-item {{ display: flex; align-items: center; gap: 8px; margin: 4px 0; }}
  .legend-dot {{ width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }}

  /* stats bar */
  #stats {{ position: fixed; top: 60px; right: 16px; background: rgba(20,20,40,0.85);
            padding: 10px 16px; border-radius: 8px; font-size: 13px;
            backdrop-filter: blur(8px); z-index: 10; display: flex; align-items: center; gap: 12px; }}
  .dim-toggle {{ display: flex; background: #1a1a2e; border-radius: 6px; overflow: hidden;
    border: 1px solid #333; }}
  .dim-toggle button {{ background: none; border: none; color: #888; padding: 4px 12px;
    font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.15s; }}
  .dim-toggle button:hover {{ color: #e0e0e0; }}
  .dim-toggle button.active {{ background: #9b59b6; color: #fff; }}

  /* controls panel */
  #controls {{ position: fixed; bottom: 16px; right: 16px; background: rgba(20,20,40,0.85);
               padding: 14px 18px; border-radius: 8px; font-size: 12px;
               backdrop-filter: blur(8px); z-index: 10; width: 240px; }}
  #controls h3 {{ margin: 0 0 10px; font-size: 13px; color: #fff;
                   display: flex; justify-content: space-between; align-items: center; }}
  #controls .toggle {{ background: none; border: none; color: #888; cursor: pointer;
                        font-size: 14px; padding: 0; }}
  #controls .toggle:hover {{ color: #fff; }}
  #controls .ctrl-body {{ overflow: hidden; transition: max-height 0.25s ease; }}
  .ctrl-row {{ display: flex; align-items: center; justify-content: space-between;
               margin: 6px 0; }}
  .ctrl-row label {{ color: #aaa; flex-shrink: 0; }}
  .ctrl-row input[type=range] {{ width: 110px; accent-color: #9b59b6; }}
  .ctrl-row .val {{ color: #fff; width: 35px; text-align: right; font-variant-numeric: tabular-nums; }}
  .ctrl-row select {{ background: #1a1a2e; color: #e0e0e0; border: 1px solid #333;
                       border-radius: 4px; padding: 2px 4px; font-size: 12px; }}
  .ctrl-row button {{ background: #333; color: #e0e0e0; border: none; border-radius: 4px;
                       padding: 4px 10px; cursor: pointer; font-size: 12px; }}
  .ctrl-row button:hover {{ background: #555; }}
  .ctrl-sep {{ border-top: 1px solid rgba(255,255,255,0.08); margin: 8px 0; }}

  /* info panel */
  #info {{ position: fixed; bottom: 0; left: 0; right: 0;
           background: rgba(20,20,40,0.92); backdrop-filter: blur(12px);
           padding: 20px 28px; transform: translateY(100%);
           transition: transform 0.25s ease; z-index: 20;
           border-top: 1px solid rgba(255,255,255,0.1);
           max-height: 40vh; overflow-y: auto; }}
  #info.open {{ transform: translateY(0); }}
  #info h2 {{ margin: 0 0 4px; font-size: 18px; }}
  #info .type-badge {{ display: inline-block; padding: 2px 10px; border-radius: 12px;
                       font-size: 12px; font-weight: 600; margin-bottom: 8px; }}
  #info .desc {{ color: #b0b0c0; line-height: 1.5; margin: 8px 0; }}
  #info .connections {{ color: #888; font-size: 13px; }}
  #info .close {{ position: absolute; top: 12px; right: 16px; background: none;
                  border: none; color: #888; font-size: 20px; cursor: pointer; }}
  #info .close:hover {{ color: #fff; }}

  /* search panel */
  #search-panel {{ position: fixed; top: 60px; left: 50%; transform: translateX(-50%);
    z-index: 15; width: 320px; }}
  #search-panel input {{ width: 100%; background: rgba(20,20,40,0.92); border: 1px solid #333;
    border-radius: 8px; color: #e0e0e0; padding: 8px 14px 8px 32px; font-size: 13px;
    font-family: inherit; backdrop-filter: blur(8px); outline: none;
    transition: border-color 0.15s; }}
  #search-panel input:focus {{ border-color: #9b59b6; }}
  #search-panel input::placeholder {{ color: #555; }}
  #search-panel .icon {{ position: absolute; left: 10px; top: 9px; color: #555;
    font-size: 14px; pointer-events: none; }}
  #search-results {{ margin-top: 4px; background: rgba(20,20,40,0.95); border: 1px solid #333;
    border-radius: 8px; max-height: 260px; overflow-y: auto; display: none;
    backdrop-filter: blur(8px); }}
  #search-results.open {{ display: block; }}
  .sr-item {{ display: flex; align-items: center; gap: 8px; padding: 7px 12px;
    cursor: pointer; font-size: 13px; transition: background 0.1s; }}
  .sr-item:hover, .sr-item.selected {{ background: rgba(155,89,182,0.15); }}
  .sr-item .sr-dot {{ width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }}
  .sr-item .sr-name {{ flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .sr-item .sr-type {{ color: #666; font-size: 11px; flex-shrink: 0; }}
  .sr-count {{ padding: 6px 12px; color: #555; font-size: 11px; border-top: 1px solid #222; }}
</style>
</head>
<body>

<nav class="topnav">
  <a href="/graph" class="brand">GraphRAG</a>
  <a href="/chat">Chat</a>
  <a href="/graph" class="active">Graph</a>
  <a href="/manage">Manage</a>
  <a href="/upload">Upload</a>
</nav>

<div id="legend">
  <h3>Entity Types</h3>
</div>

<div id="stats">
  <span id="stats-text"></span>
  <div class="dim-toggle">
    <button id="btn-2d" onclick="switchDimension(false)">2D</button>
    <button id="btn-3d" class="active" onclick="switchDimension(true)">3D</button>
  </div>
</div>

<div id="search-panel">
  <span class="icon">&#x1F50D;</span>
  <input type="text" id="node-search" placeholder="Search nodes..." autocomplete="off">
  <div id="search-results"></div>
</div>

<div id="info">
  <button class="close" onclick="document.getElementById('info').classList.remove('open')">&times;</button>
  <h2 id="info-label"></h2>
  <span class="type-badge" id="info-type"></span>
  <div class="desc" id="info-desc"></div>
  <div class="connections" id="info-conn"></div>
</div>

<div id="controls">
  <h3>Physics <button class="toggle" id="ctrl-toggle">&#9660;</button></h3>
  <div class="ctrl-body" id="ctrl-body">
    <div class="ctrl-row">
      <label>Charge</label>
      <input type="range" id="charge" min="-500" max="0" value="-120" step="10">
      <span class="val" id="charge-val">-120</span>
    </div>
    <div class="ctrl-row">
      <label>Link dist</label>
      <input type="range" id="linkdist" min="10" max="300" value="30" step="5">
      <span class="val" id="linkdist-val">30</span>
    </div>
    <div class="ctrl-row">
      <label>Center</label>
      <input type="range" id="center" min="0" max="2" value="1" step="0.1">
      <span class="val" id="center-val">1.0</span>
    </div>
    <div class="ctrl-row">
      <label>Gravity</label>
      <input type="range" id="gravity" min="0" max="0.3" value="0.08" step="0.01">
      <span class="val" id="gravity-val">0.08</span>
    </div>
    <div class="ctrl-row">
      <label>Damping</label>
      <input type="range" id="decay" min="0.1" max="0.9" value="0.5" step="0.05">
      <span class="val" id="decay-val">0.50</span>
    </div>
    <div class="ctrl-row">
      <label>Charge range</label>
      <input type="range" id="chargemax" min="50" max="1000" value="250" step="25">
      <span class="val" id="chargemax-val">250</span>
    </div>
    <div class="ctrl-sep"></div>
    <div class="ctrl-row">
      <label>Link curve</label>
      <input type="range" id="curve" min="0" max="0.5" value="0" step="0.05">
      <span class="val" id="curve-val">0</span>
    </div>
    <div class="ctrl-row">
      <label>Node size</label>
      <input type="range" id="nodesize" min="0.5" max="5" value="1" step="0.25">
      <span class="val" id="nodesize-val">1.0</span>
    </div>
    <div class="ctrl-sep"></div>
    <div class="ctrl-row">
      <label>DAG mode</label>
      <select id="dagmode">
        <option value="">None</option>
        <option value="td">Top-down</option>
        <option value="bu">Bottom-up</option>
        <option value="lr">Left-right</option>
        <option value="rl">Right-left</option>
        <option value="radialout">Radial out</option>
        <option value="radialin">Radial in</option>
      </select>
    </div>
    <div class="ctrl-row">
      <button id="reheat">Reheat</button>
      <button id="fit">Fit view</button>
    </div>
  </div>
</div>

<div id="graph"></div>

<script>
const rawData = {graph_json};

// build legend from actual types present
const typeColors = {{}};
rawData.nodes.forEach(n => {{ typeColors[n.type] = n.color; }});
const legendEl = document.getElementById('legend');
Object.entries(typeColors).sort().forEach(([t, c]) => {{
  const item = document.createElement('div');
  item.className = 'legend-item';
  item.innerHTML = `<span class="legend-dot" style="background:${{c}}"></span>${{t || 'unknown'}}`;
  legendEl.appendChild(item);
}});

// stats
document.getElementById('stats-text').textContent =
  `${{rawData.nodes.length}} nodes \\u00b7 ${{rawData.links.length}} edges`;

// --- graph state ---
let graph = null;
let is3D = true;
let highlightNodes = new Set();
let highlightLinks = new Set();
let searchMatchNodes = new Set();  // nodes matching current search

function freshData() {{
  return {{
    nodes: rawData.nodes.map(n => ({{...n}})),
    links: rawData.links.map(l => ({{...l}})),
  }};
}}

function showInfoPanel(node, graphData) {{
  document.getElementById('info-label').textContent = node.label;
  const badge = document.getElementById('info-type');
  badge.textContent = node.type || 'unknown';
  badge.style.background = node.color;
  badge.style.color = '#fff';
  document.getElementById('info-desc').textContent = node.description || 'No description available.';
  const connected = [];
  graphData.links.forEach(link => {{
    const src = typeof link.source === 'object' ? link.source : null;
    const tgt = typeof link.target === 'object' ? link.target : null;
    if (src && tgt) {{
      if (src.id === node.id) connected.push(`\\u2192 ${{tgt.label}} (${{link.keywords}})`);
      else if (tgt.id === node.id) connected.push(`\\u2190 ${{src.label}} (${{link.keywords}})`);
    }}
  }});
  document.getElementById('info-conn').innerHTML =
    `<strong>${{node.degree}} connections</strong><br>` +
    connected.map(c => `<span style="color:#b0b0c0">${{c}}</span>`).join('<br>');
  document.getElementById('info').classList.add('open');
}}

function buildGraph(use3D) {{
  is3D = use3D;
  highlightNodes.clear();
  highlightLinks.clear();

  // tear down previous
  const container = document.getElementById('graph');
  if (graph) {{
    graph._destructor && graph._destructor();
    container.innerHTML = '';
  }}

  const gData = freshData();
  const Constructor = use3D ? ForceGraph3D : ForceGraph;
  graph = new Constructor(container)
    .graphData(gData)
    .backgroundColor('#0f0f1a')
    .nodeVal(n => n.val)
    .nodeColor(n => {{
      if (searchMatchNodes.size > 0) {{
        return searchMatchNodes.has(n.id) ? n.color : '#1a1a2e';
      }}
      if (highlightNodes.size === 0) return n.color;
      return highlightNodes.has(n) ? n.color : '#222233';
    }})
    .nodeLabel(n => `<div style="background:rgba(20,20,40,0.9);padding:6px 10px;border-radius:6px;
      font-family:sans-serif;font-size:13px;color:#fff;border:1px solid ${{n.color}}">
      <strong>${{n.label}}</strong><br>
      <span style="color:${{n.color}}">${{n.type}}</span>
      &middot; ${{n.degree}} connections
    </div>`)
    .linkColor(link => {{
      if (highlightLinks.size === 0) return 'rgba(255,255,255,0.15)';
      return highlightLinks.has(link) ? 'rgba(255,255,255,0.7)' : 'rgba(255,255,255,0.03)';
    }})
    .linkWidth(link => highlightLinks.has(link) ? 2 : 0.3)
    .linkDirectionalArrowLength(3)
    .linkDirectionalArrowRelPos(1)
    .linkDirectionalParticles(link => highlightLinks.has(link) ? 3 : 0)
    .linkDirectionalParticleWidth(1.5)
    .linkLabel(link => link.keywords)
    .onNodeHover(node => {{
      highlightNodes.clear();
      highlightLinks.clear();
      if (node) {{
        highlightNodes.add(node);
        gData.links.forEach(link => {{
          const src = typeof link.source === 'object' ? link.source : null;
          const tgt = typeof link.target === 'object' ? link.target : null;
          if (src === node || tgt === node) {{
            if (src) highlightNodes.add(src);
            if (tgt) highlightNodes.add(tgt);
            highlightLinks.add(link);
          }}
        }});
      }}
      document.body.style.cursor = node ? 'pointer' : 'default';
    }})
    .onNodeClick(node => {{
      if (!node) return;
      if (use3D) {{
        const distance = 120;
        const distRatio = 1 + distance / Math.hypot(node.x, node.y, node.z);
        graph.cameraPosition(
          {{ x: node.x * distRatio, y: node.y * distRatio, z: node.z * distRatio }},
          node, 1000
        );
      }} else {{
        graph.centerAt(node.x, node.y, 1000);
        graph.zoom(4, 1000);
      }}
      showInfoPanel(node, gData);
    }})
    .d3VelocityDecay(0.5)
    .warmupTicks(100)
    .cooldownTicks(200);

  // 3D-specific settings
  if (use3D) {{
    graph.nodeOpacity(0.9);
    graph.linkOpacity(0.6);
    graph.linkDirectionalParticleColor(link => {{
      const src = typeof link.source === 'object' ? link.source : null;
      return src ? src.color : '#ffffff';
    }});
  }}

  // forces
  graph.d3Force('radial', d3.forceRadial(0).strength(0.08));
  graph.d3Force('charge').distanceMax(250);

  // apply current slider values
  graph.d3Force('charge').strength(parseFloat(document.getElementById('charge').value));
  graph.d3Force('link').distance(parseFloat(document.getElementById('linkdist').value));
  graph.d3Force('center').strength(parseFloat(document.getElementById('center').value));
  graph.d3Force('radial').strength(parseFloat(document.getElementById('gravity').value));
  graph.d3Force('charge').distanceMax(parseFloat(document.getElementById('chargemax').value));
  graph.d3VelocityDecay(parseFloat(document.getElementById('decay').value));
  graph.linkCurvature(parseFloat(document.getElementById('curve').value));

  const dagVal = document.getElementById('dagmode').value;
  if (dagVal) graph.dagMode(dagVal);

  setTimeout(() => graph.zoomToFit(400, 40), 500);

  // update toggle buttons
  document.getElementById('btn-2d').classList.toggle('active', !use3D);
  document.getElementById('btn-3d').classList.toggle('active', use3D);
}}

function switchDimension(use3D) {{
  if (use3D === is3D) return;
  buildGraph(use3D);
}}

// --- controls ---
const wire = (id, cb) => {{
  const el = document.getElementById(id);
  const valEl = document.getElementById(id + '-val');
  el.addEventListener('input', () => {{
    if (valEl) valEl.textContent = el.value;
    cb(parseFloat(el.value));
  }});
}};

wire('charge', v => {{
  graph.d3Force('charge').strength(v);
  graph.d3ReheatSimulation();
}});
wire('linkdist', v => {{
  graph.d3Force('link').distance(v);
  graph.d3ReheatSimulation();
}});
wire('center', v => {{
  graph.d3Force('center').strength(v);
  graph.d3ReheatSimulation();
}});
wire('gravity', v => {{
  graph.d3Force('radial').strength(v);
  graph.d3ReheatSimulation();
}});
wire('decay', v => {{
  graph.d3VelocityDecay(v);
  graph.d3ReheatSimulation();
}});
wire('chargemax', v => {{
  graph.d3Force('charge').distanceMax(v);
  graph.d3ReheatSimulation();
}});
wire('curve', v => graph.linkCurvature(v));
wire('nodesize', v => {{
  graph.nodeVal(n => (2 + n.degree * 1.5) * v);
}});

document.getElementById('dagmode').addEventListener('change', e => {{
  graph.dagMode(e.target.value || null);
  graph.d3ReheatSimulation();
}});
document.getElementById('reheat').addEventListener('click', () => {{
  graph.d3ReheatSimulation();
}});
document.getElementById('fit').addEventListener('click', () => {{
  graph.zoomToFit(400, 40);
}});

// toggle controls panel
document.getElementById('ctrl-toggle').addEventListener('click', () => {{
  const body = document.getElementById('ctrl-body');
  const btn = document.getElementById('ctrl-toggle');
  if (body.style.maxHeight === '0px') {{
    body.style.maxHeight = '400px';
    btn.innerHTML = '&#9660;';
  }} else {{
    body.style.maxHeight = '0px';
    btn.innerHTML = '&#9654;';
  }}
}});

// --- search ---
const searchInput = document.getElementById('node-search');
const searchResults = document.getElementById('search-results');
let searchSelectedIdx = -1;

function doSearch() {{
  const q = searchInput.value.trim().toLowerCase();
  searchResults.innerHTML = '';
  searchMatchNodes.clear();
  searchSelectedIdx = -1;

  if (!q) {{
    searchResults.classList.remove('open');
    if (graph) graph.nodeColor(graph.nodeColor());  // refresh colors
    return;
  }}

  const matches = rawData.nodes.filter(n =>
    n.label.toLowerCase().includes(q) ||
    n.type.toLowerCase().includes(q) ||
    (n.description || '').toLowerCase().includes(q)
  ).slice(0, 20);

  matches.forEach(n => searchMatchNodes.add(n.id));

  if (matches.length === 0) {{
    searchResults.innerHTML = '<div class="sr-count">No matches</div>';
    searchResults.classList.add('open');
    if (graph) graph.nodeColor(graph.nodeColor());
    return;
  }}

  matches.forEach((n, i) => {{
    const div = document.createElement('div');
    div.className = 'sr-item';
    div.dataset.idx = i;
    div.innerHTML = `<span class="sr-dot" style="background:${{n.color}}"></span>` +
      `<span class="sr-name">${{esc(n.label)}}</span>` +
      `<span class="sr-type">${{esc(n.type)}}</span>`;
    div.addEventListener('click', () => zoomToNode(n.id));
    searchResults.appendChild(div);
  }});
  searchResults.innerHTML += `<div class="sr-count">${{matches.length}} of ${{rawData.nodes.length}} nodes</div>`;
  searchResults.classList.add('open');

  if (graph) graph.nodeColor(graph.nodeColor());  // refresh colors
}}

function esc(s) {{ if (!s) return ''; const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }}

function zoomToNode(nodeId) {{
  if (!graph) return;
  const gData = graph.graphData();
  const node = gData.nodes.find(n => n.id === nodeId);
  if (!node) return;

  if (is3D) {{
    const distance = 120;
    const distRatio = 1 + distance / Math.hypot(node.x, node.y, node.z || 0);
    graph.cameraPosition(
      {{ x: node.x * distRatio, y: node.y * distRatio, z: (node.z || 0) * distRatio }},
      node, 1000
    );
  }} else {{
    graph.centerAt(node.x, node.y, 1000);
    graph.zoom(4, 1000);
  }}

  showInfoPanel(node, gData);
  searchResults.classList.remove('open');
}}

searchInput.addEventListener('input', doSearch);

searchInput.addEventListener('keydown', e => {{
  const items = searchResults.querySelectorAll('.sr-item');
  if (!items.length) return;

  if (e.key === 'ArrowDown') {{
    e.preventDefault();
    searchSelectedIdx = Math.min(searchSelectedIdx + 1, items.length - 1);
    items.forEach((it, i) => it.classList.toggle('selected', i === searchSelectedIdx));
    items[searchSelectedIdx].scrollIntoView({{ block: 'nearest' }});
  }} else if (e.key === 'ArrowUp') {{
    e.preventDefault();
    searchSelectedIdx = Math.max(searchSelectedIdx - 1, 0);
    items.forEach((it, i) => it.classList.toggle('selected', i === searchSelectedIdx));
    items[searchSelectedIdx].scrollIntoView({{ block: 'nearest' }});
  }} else if (e.key === 'Enter' && searchSelectedIdx >= 0) {{
    e.preventDefault();
    items[searchSelectedIdx].click();
  }} else if (e.key === 'Escape') {{
    searchInput.value = '';
    doSearch();
    searchInput.blur();
  }}
}});

// close results when clicking elsewhere
document.addEventListener('click', e => {{
  if (!document.getElementById('search-panel').contains(e.target)) {{
    searchResults.classList.remove('open');
  }}
}});
searchInput.addEventListener('focus', () => {{
  if (searchInput.value.trim()) searchResults.classList.add('open');
}});

// --- init ---
buildGraph(true);
</script>
</body>
</html>"""

    return HTMLResponse(html)
