"""Content-Hashed Merkle-AST-FTS5 Workspace Context Index for Lucid Machines Agents."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        "studio_env",
        ".venv",
        "venv",
        "dist",
        "build",
        "checkpoints",
        "checkpoints_full",
        "data",
        "exports",
        "unsloth_compiled_cache",
        "wandb",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".next",
        ".vs",
        "obj",
        "bin",
        "publish",
    }
)

_PROTECTED_ROOT_SEGMENTS: frozenset[str] = frozenset({"checkpoints", "data", "exports", "papers", ".git"})

_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pt",
        ".pth",
        ".safetensors",
        ".gguf",
        ".bin",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".ico",
        ".webp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".7z",
        ".whl",
        ".pyc",
        ".pyo",
        ".o",
        ".obj",
        ".lib",
        ".a",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
        ".sqlite",
        ".db",
    }
)

_MAX_INDEX_FILE_BYTES = 512 * 1024
_DEPTH_BUDGETS: dict[str, tuple[int, int]] = {
    "reflex": (700, 3),
    "limbic": (2400, 6),
    "cortex": (5200, 10),
}

_CAMEL_RE_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_RE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")

_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+[^;]*?\s+from\s+|import\s+|require\s*\(\s*)['"]([^'"]+)['"]""",
    re.MULTILINE,
)
_JS_SYMBOL_RE = re.compile(
    r"""^(?:export\s+(?:default\s+)?)?(?:async\s+)?(function\*?|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(\([^)]*\))?""",
    re.MULTILINE,
)
_JS_CONST_FN_RE = re.compile(
    r"""^(?:export\s+)?(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:React\.memo\s*\(\s*)?(?:async\s+)?(?:function\s*[A-Za-z0-9_$]*\s*)?(\([^)]*\)\s*(?:=>)?|\b)""",
    re.MULTILINE,
)
_C_LIKE_INCLUDE_RE = re.compile(r"""^\s*#\s*include\s+[<"]([^>"]+)[>"]""", re.MULTILINE)
_C_LIKE_SYMBOL_RE = re.compile(
    r"""^(?:pub\s+)?(?:async\s+)?(fn|struct|enum|trait|class|def|func)\s+([A-Za-z_][A-Za-z0-9_]*)""",
    re.MULTILINE,
)
_MD_HEADING_RE = re.compile(r"""^(#{1,3})\s+(.+?)\s*$""", re.MULTILINE)


def _blake2b_hex(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def split_code_identifiers(text: str) -> list[str]:
    """Tokenize code/paths splitting camelCase, PascalCase, snake_case, and digits."""
    if not text:
        return []
    out: list[str] = []
    seen_raw: list[str] = _TOKEN_SPLIT_RE.findall(text)
    for raw in seen_raw:
        low_raw = raw.lower()
        if len(low_raw) >= 2:
            out.append(low_raw)
        step1 = _CAMEL_RE_2.sub(r"\1 \2", raw)
        step2 = _CAMEL_RE_1.sub(r"\1 \2", step1)
        for part in step2.replace("_", " ").split():
            lp = part.lower()
            if len(lp) >= 2 and lp != low_raw:
                out.append(lp)
    return out


def compute_simhash64(tokens: list[str]) -> str:
    """Compute a deterministic 64-bit SimHash encoded as a 16-char hex string."""
    if not tokens:
        return "0" * 16
    weights = [0] * 64
    for tok in tokens[:2500]:
        digest = hashlib.blake2b(tok.encode("utf-8", errors="ignore"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        for bit in range(64):
            if (val >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1
    fp = 0
    for bit in range(64):
        if weights[bit] > 0:
            fp |= 1 << bit
    return f"{fp:016x}"


def simhash_similarity(hex_a: str, hex_b: str) -> float:
    """Return normalized [0, 1] similarity between two 64-bit hex SimHashes."""
    try:
        dist = (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
        return max(0.0, 1.0 - (dist / 64.0))
    except Exception:
        return 0.0


def _first_line(doc: str | None, max_len: int = 120) -> str:
    if not doc:
        return ""
    lines = doc.strip().splitlines()
    if not lines:
        return ""
    return lines[0].strip()[:max_len]


def _extract_python_structure(text: str) -> tuple[list[dict[str, Any]], list[str], str]:
    symbols: list[dict[str, Any]] = []
    imports: list[str] = []
    module_summary = ""
    try:
        tree = ast.parse(text)
        module_summary = _first_line(ast.get_docstring(tree))

        def _fmt_args(args_node: ast.arguments) -> str:
            names = [a.arg for a in list(args_node.posonlyargs) + list(args_node.args)]
            if args_node.vararg:
                names.append(f"*{args_node.vararg.arg}")
            if args_node.kwonlyargs:
                names.extend(a.arg for a in args_node.kwonlyargs)
            if args_node.kwarg:
                names.append(f"**{args_node.kwarg.arg}")
            sig = ", ".join(names[:6])
            if len(names) > 6:
                sig += ", ..."
            return f"({sig})"

        def _visit(node: ast.AST, prefix: str = "") -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.Import):
                    for alias in child.names:
                        if alias.name:
                            imports.append(alias.name)
                elif isinstance(child, ast.ImportFrom):
                    mod = child.module or ""
                    if mod:
                        imports.append(mod)
                elif isinstance(child, ast.ClassDef):
                    qname = f"{prefix}.{child.name}" if prefix else child.name
                    symbols.append(
                        {
                            "name": qname,
                            "kind": "class",
                            "signature": "",
                            "start_line": int(child.lineno),
                            "end_line": int(getattr(child, "end_lineno", child.lineno) or child.lineno),
                            "summary": _first_line(ast.get_docstring(child)),
                        }
                    )
                    _visit(child, qname)
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{prefix}.{child.name}" if prefix else child.name
                    kind = "method" if prefix else ("async_fn" if isinstance(child, ast.AsyncFunctionDef) else "function")
                    symbols.append(
                        {
                            "name": qname,
                            "kind": kind,
                            "signature": _fmt_args(child.args),
                            "start_line": int(child.lineno),
                            "end_line": int(getattr(child, "end_lineno", child.lineno) or child.lineno),
                            "summary": _first_line(ast.get_docstring(child)),
                        }
                    )

        _visit(tree)
    except Exception:
        return _extract_generic_structure(text, ".py")
    dedup_imports = list(dict.fromkeys(imports))
    return symbols, dedup_imports, module_summary


def _line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _extract_generic_structure(text: str, ext: str) -> tuple[list[dict[str, Any]], list[str], str]:
    symbols: list[dict[str, Any]] = []
    imports: list[str] = []
    lines = text.splitlines()
    summary = ""
    for ln in lines[:12]:
        s = ln.strip()
        if s and not s.startswith(("#!", "// eslint", "/*")):
            summary = s[:120]
            break

    ext_low = ext.lower()
    if ext_low in {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}:
        imports.extend(m.group(1) for m in _JS_IMPORT_RE.finditer(text))
        for m in _JS_SYMBOL_RE.finditer(text):
            ln = _line_of_offset(text, m.start())
            symbols.append(
                {
                    "name": m.group(2),
                    "kind": m.group(1).rstrip("*"),
                    "signature": (m.group(3) or "").strip()[:80],
                    "start_line": ln,
                    "end_line": min(len(lines), ln + 35),
                    "summary": "",
                }
            )
        for m in _JS_CONST_FN_RE.finditer(text):
            ln = _line_of_offset(text, m.start())
            sig = (m.group(2) or "").strip()
            if "=>" in sig or "function" in m.group(0) or "React.memo" in m.group(0):
                symbols.append(
                    {
                        "name": m.group(1),
                        "kind": "function",
                        "signature": sig.replace("=>", "").strip()[:80],
                        "start_line": ln,
                        "end_line": min(len(lines), ln + 35),
                        "summary": "",
                    }
                )
    elif ext_low in {".md", ".mdx", ".rst"}:
        for m in _MD_HEADING_RE.finditer(text):
            ln = _line_of_offset(text, m.start())
            symbols.append(
                {
                    "name": m.group(2).strip()[:80],
                    "kind": f"h{len(m.group(1))}",
                    "signature": "",
                    "start_line": ln,
                    "end_line": min(len(lines), ln + 30),
                    "summary": "",
                }
            )
    elif ext_low in {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".rs", ".go", ".py"}:
        imports.extend(m.group(1) for m in _C_LIKE_INCLUDE_RE.finditer(text))
        for m in _C_LIKE_SYMBOL_RE.finditer(text):
            ln = _line_of_offset(text, m.start())
            symbols.append(
                {
                    "name": m.group(2),
                    "kind": m.group(1),
                    "signature": "",
                    "start_line": ln,
                    "end_line": min(len(lines), ln + 35),
                    "summary": "",
                }
            )

    # Deduplicate symbols by (name, start_line)
    seen: set[tuple[str, int]] = set()
    uniq_syms: list[dict[str, Any]] = []
    for sym in symbols[:80]:
        key = (sym["name"], sym["start_line"])
        if key not in seen:
            seen.add(key)
            uniq_syms.append(sym)
    return uniq_syms, list(dict.fromkeys(imports)), summary


def _build_chunks(
    rel_path: str,
    text: str,
    symbols: list[dict[str, Any]],
    content_hash: str,
    *,
    max_chunk_lines: int = 80,
) -> list[dict[str, Any]]:
    lines = text.splitlines()
    if not lines:
        return []
    chunks: list[dict[str, Any]] = []
    covered: set[int] = set()
    for sym in symbols[:45]:
        s_ln = max(1, int(sym.get("start_line") or 1))
        e_ln = min(len(lines), max(s_ln, min(s_ln + max_chunk_lines - 1, int(sym.get("end_line") or s_ln))))
        snippet = "\n".join(lines[s_ln - 1 : e_ln])[:3200]
        sym_name = str(sym.get("name") or "")
        code_toks = " ".join(split_code_identifiers(f"{rel_path} {sym_name} {snippet[:1500]}"))
        chunks.append(
            {
                "symbol": sym_name,
                "start_line": s_ln,
                "end_line": e_ln,
                "content": snippet,
                "code_tokens": code_toks,
                "content_hash": content_hash,
            }
        )
        covered.update(range(s_ln, e_ln + 1))

    if not chunks:
        step = max_chunk_lines
        for start in range(1, min(len(lines) + 1, 321), step):
            end = min(len(lines), start + step - 1)
            snippet = "\n".join(lines[start - 1 : end])[:3200]
            code_toks = " ".join(split_code_identifiers(f"{rel_path} {snippet[:1500]}"))
            chunks.append(
                {
                    "symbol": "",
                    "start_line": start,
                    "end_line": end,
                    "content": snippet,
                    "code_tokens": code_toks,
                    "content_hash": content_hash,
                }
            )
    return chunks


class WorkspaceContextIndex:
    """Content-addressed Merkle-AST-FTS5 context engine for coding & inference agents."""

    def __init__(self, workspace: str | Path = ".", store_dir: str | Path = "checkpoints/agent_harness") -> None:
        self.workspace = Path(workspace).resolve(strict=False)
        raw_store = Path(store_dir)
        if not raw_store.is_absolute():
            # Keep relative defaults anchored cleanly unless cwd already targets them
            raw_store = (self.workspace / raw_store).resolve(strict=False) if not raw_store.exists() else raw_store.resolve(strict=False)
        self.store_dir = raw_store
        ws_id = _blake2b_hex(str(self.workspace).lower().encode("utf-8"))[:16]
        self.index_dir = self.store_dir / "context_index"
        self.db_path = self.index_dir / f"{ws_id}.sqlite"
        self._lock = threading.RLock()
        self._has_fts5 = True
        self._root_hash = ""
        self._last_sync_ms = 0.0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS content_cache (
                        content_hash TEXT PRIMARY KEY,
                        ext TEXT NOT NULL,
                        line_count INTEGER NOT NULL,
                        summary TEXT NOT NULL,
                        symbols_json TEXT NOT NULL,
                        imports_json TEXT NOT NULL,
                        simhash TEXT NOT NULL,
                        chunks_json TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS files (
                        path TEXT PRIMARY KEY,
                        mtime_ns INTEGER NOT NULL,
                        size INTEGER NOT NULL,
                        content_hash TEXT NOT NULL,
                        ext TEXT NOT NULL,
                        line_count INTEGER NOT NULL,
                        summary TEXT NOT NULL,
                        imports_json TEXT NOT NULL,
                        simhash TEXT NOT NULL,
                        centrality REAL NOT NULL DEFAULT 1.0
                    );
                    CREATE TABLE IF NOT EXISTS symbols (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        path TEXT NOT NULL,
                        name TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        signature TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        summary TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(path);
                    CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
                    """
                )
                try:
                    conn.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                            path,
                            symbol,
                            code_tokens,
                            content,
                            start_line UNINDEXED,
                            end_line UNINDEXED,
                            content_hash UNINDEXED
                        )
                        """
                    )
                    self._has_fts5 = True
                except sqlite3.OperationalError:
                    self._has_fts5 = False
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS chunks_plain (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            path TEXT NOT NULL,
                            symbol TEXT NOT NULL,
                            code_tokens TEXT NOT NULL,
                            content TEXT NOT NULL,
                            start_line INTEGER NOT NULL,
                            end_line INTEGER NOT NULL,
                            content_hash TEXT NOT NULL
                        )
                        """
                    )
                row = conn.execute("SELECT value FROM meta WHERE key = 'root_hash'").fetchone()
                if row:
                    self._root_hash = str(row["value"] or "")
                conn.commit()
            finally:
                conn.close()

    def _is_indexable_file(self, path: Path, rel_parts: tuple[str, ...]) -> bool:
        if not rel_parts:
            return False
        if rel_parts[0].lower() in _PROTECTED_ROOT_SEGMENTS:
            return False
        if any(part.lower() in _SKIP_DIRS for part in rel_parts):
            return False
        name_low = path.name.lower()
        if name_low == ".env" or name_low.startswith(".env.") or name_low.endswith((".pem", ".key", ".p12")):
            return False
        if path.suffix.lower() in _BINARY_EXTENSIONS:
            return False
        return True

    def _iter_workspace_files(self) -> list[tuple[str, Path]]:
        if not self.workspace.is_dir():
            return []
        collected: list[tuple[str, Path]] = []
        root_resolved = self.workspace.resolve(strict=False)
        for dirpath, dirnames, filenames in os.walk(root_resolved, topdown=True, followlinks=False):
            dp = Path(dirpath)
            try:
                rel_dir = dp.relative_to(root_resolved)
                rel_dir_parts = rel_dir.parts if str(rel_dir) != "." else ()
            except ValueError:
                dirnames[:] = []
                continue

            # Prune skipped directories in-place
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d.lower() in _SKIP_DIRS:
                    continue
                if not rel_dir_parts and d.lower() in _PROTECTED_ROOT_SEGMENTS:
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fp = dp / fname
                rel_parts = (*rel_dir_parts, fname)
                if not self._is_indexable_file(fp, rel_parts):
                    continue
                rel_posix = "/".join(rel_parts)
                collected.append((rel_posix, fp))
                if len(collected) >= 6000:
                    return collected
        return collected

    def _parse_and_extract(self, rel_path: str, raw_bytes: bytes, ext: str) -> dict[str, Any]:
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        line_count = len(lines)
        if ext.lower() == ".py":
            symbols, imports, summary = _extract_python_structure(text)
        else:
            symbols, imports, summary = _extract_generic_structure(text, ext)
        tokens = split_code_identifiers(f"{rel_path} {text[:30000]}")
        simhash = compute_simhash64(tokens)
        content_hash = _blake2b_hex(raw_bytes)
        chunks = _build_chunks(rel_path, text, symbols, content_hash)
        return {
            "content_hash": content_hash,
            "ext": ext,
            "line_count": line_count,
            "summary": summary,
            "symbols": symbols,
            "imports": imports,
            "simhash": simhash,
            "chunks": chunks,
        }

    def _write_file_index_rows(self, conn: sqlite3.Connection, rel_path: str, mtime_ns: int, size: int, data: dict[str, Any]) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO files (path, mtime_ns, size, content_hash, ext, line_count, summary, imports_json, simhash, centrality)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT centrality FROM files WHERE path = ?), 1.0))
            """,
            (
                rel_path,
                mtime_ns,
                size,
                data["content_hash"],
                data["ext"],
                data["line_count"],
                data["summary"],
                json.dumps(data["imports"]),
                data["simhash"],
                rel_path,
            ),
        )
        conn.execute("DELETE FROM symbols WHERE path = ?", (rel_path,))
        for sym in data["symbols"]:
            conn.execute(
                """
                INSERT INTO symbols (path, name, kind, signature, start_line, end_line, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rel_path,
                    str(sym.get("name") or ""),
                    str(sym.get("kind") or "symbol"),
                    str(sym.get("signature") or ""),
                    int(sym.get("start_line") or 1),
                    int(sym.get("end_line") or 1),
                    str(sym.get("summary") or ""),
                ),
            )

        chunk_table = "chunks_fts" if self._has_fts5 else "chunks_plain"
        conn.execute(f"DELETE FROM {chunk_table} WHERE path = ?", (rel_path,))
        for ch in data["chunks"]:
            conn.execute(
                f"""
                INSERT INTO {chunk_table} (path, symbol, code_tokens, content, start_line, end_line, content_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rel_path,
                    str(ch.get("symbol") or ""),
                    str(ch.get("code_tokens") or ""),
                    str(ch.get("content") or ""),
                    int(ch.get("start_line") or 1),
                    int(ch.get("end_line") or 1),
                    str(ch.get("content_hash") or data["content_hash"]),
                ),
            )

    def _recompute_centrality_and_merkle(self, conn: sqlite3.Connection) -> str:
        rows = conn.execute("SELECT path, content_hash, imports_json FROM files ORDER BY path").fetchall()
        inbound: dict[str, int] = {}
        stem_to_paths: dict[str, list[str]] = {}
        for row in rows:
            p = str(row["path"])
            stem = Path(p).stem.lower()
            stem_to_paths.setdefault(stem, []).append(p)
            no_ext = p.rsplit(".", 1)[0].replace("/", ".").lower()
            stem_to_paths.setdefault(no_ext, []).append(p)

        for row in rows:
            try:
                imps = json.loads(row["imports_json"] or "[]")
            except Exception:
                imps = []
            for imp in imps:
                imp_norm = str(imp or "").strip().lstrip("./").replace("/", ".").lower()
                if not imp_norm:
                    continue
                for target_p in stem_to_paths.get(imp_norm, ()):
                    inbound[target_p] = inbound.get(target_p, 0) + 1
                last_seg = imp_norm.split(".")[-1]
                for target_p in stem_to_paths.get(last_seg, ()):
                    inbound[target_p] = inbound.get(target_p, 0) + 1

        sym_counts: dict[str, int] = {}
        for srow in conn.execute("SELECT path, COUNT(*) AS cnt FROM symbols GROUP BY path").fetchall():
            sym_counts[str(srow["path"])] = int(srow["cnt"] or 0)

        # Build bottom-up directory Merkle digests + update file centrality
        dir_children: dict[str, list[tuple[str, str]]] = {}
        for row in rows:
            p = str(row["path"])
            chash = str(row["content_hash"])
            cent = round(1.0 + math.log1p(inbound.get(p, 0) + sym_counts.get(p, 0) * 0.25), 4)
            conn.execute("UPDATE files SET centrality = ? WHERE path = ?", (cent, p))
            parent = "/".join(p.split("/")[:-1])
            name = p.split("/")[-1]
            dir_children.setdefault(parent, []).append((name, chash))

        if not rows:
            root_hash = _blake2b_hex(b"empty")
        else:
            all_dirs = set(dir_children.keys())
            for d in list(all_dirs):
                cur = d
                while cur:
                    all_dirs.add(cur)
                    cur = "/".join(cur.split("/")[:-1]) if "/" in cur else ""
            all_dirs.add("")
            dir_hashes: dict[str, str] = {}
            for d in sorted(all_dirs, key=lambda x: (x.count("/"), x), reverse=True):
                entries = list(dir_children.get(d, []))
                prefix = f"{d}/" if d else ""
                for child_d, child_h in dir_hashes.items():
                    if child_d and child_d.startswith(prefix):
                        rest = child_d[len(prefix) :]
                        if "/" not in rest:
                            entries.append((f"{rest}/", child_h))
                entries.sort(key=lambda item: item[0])
                payload = "\n".join(f"{n}:{h}" for n, h in entries).encode("utf-8")
                dir_hashes[d] = _blake2b_hex(payload)
            root_hash = dir_hashes[""]

        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('root_hash', ?)", (root_hash,))
        self._root_hash = root_hash
        return root_hash

    def sync(self, *, force: bool = False) -> dict[str, Any]:
        """Incrementally synchronize the content-addressed Merkle + AST + FTS5 index."""
        t0 = time.perf_counter()
        with self._lock:
            candidates = self._iter_workspace_files()
            conn = self._connect()
            added = 0
            updated = 0
            unchanged = 0
            cache_hits = 0
            removed = 0
            try:
                existing = {
                    str(r["path"]): (int(r["mtime_ns"]), int(r["size"]), str(r["content_hash"]))
                    for r in conn.execute("SELECT path, mtime_ns, size, content_hash FROM files").fetchall()
                }
                seen_paths: set[str] = set()
                dirty = False

                for rel_path, fp in candidates:
                    seen_paths.add(rel_path)
                    try:
                        st = fp.stat()
                    except OSError:
                        continue
                    if st.st_size > _MAX_INDEX_FILE_BYTES:
                        continue
                    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
                    size = int(st.st_size)
                    prev = existing.get(rel_path)
                    if not force and prev is not None and prev[0] == mtime_ns and prev[1] == size:
                        unchanged += 1
                        continue

                    try:
                        raw_bytes = fp.read_bytes()
                    except OSError:
                        continue
                    if b"\x00" in raw_bytes[:4096]:
                        continue
                    chash = _blake2b_hex(raw_bytes)
                    if not force and prev is not None and prev[2] == chash:
                        conn.execute(
                            "UPDATE files SET mtime_ns = ?, size = ? WHERE path = ?",
                            (mtime_ns, size, rel_path),
                        )
                        unchanged += 1
                        continue

                    cached = conn.execute(
                        "SELECT * FROM content_cache WHERE content_hash = ?", (chash,)
                    ).fetchone()
                    if cached is not None:
                        cache_hits += 1
                        data = {
                            "content_hash": chash,
                            "ext": str(cached["ext"]),
                            "line_count": int(cached["line_count"]),
                            "summary": str(cached["summary"]),
                            "symbols": json.loads(cached["symbols_json"] or "[]"),
                            "imports": json.loads(cached["imports_json"] or "[]"),
                            "simhash": str(cached["simhash"]),
                            "chunks": json.loads(cached["chunks_json"] or "[]"),
                        }
                    else:
                        try:
                            data = self._parse_and_extract(rel_path, raw_bytes, fp.suffix.lower())
                        except Exception:
                            continue
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO content_cache
                            (content_hash, ext, line_count, summary, symbols_json, imports_json, simhash, chunks_json)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                chash,
                                data["ext"],
                                data["line_count"],
                                data["summary"],
                                json.dumps(data["symbols"]),
                                json.dumps(data["imports"]),
                                data["simhash"],
                                json.dumps(data["chunks"]),
                            ),
                        )

                    self._write_file_index_rows(conn, rel_path, mtime_ns, size, data)
                    dirty = True
                    if prev is None:
                        added += 1
                    else:
                        updated += 1

                chunk_table = "chunks_fts" if self._has_fts5 else "chunks_plain"
                for old_path in set(existing.keys()) - seen_paths:
                    conn.execute("DELETE FROM files WHERE path = ?", (old_path,))
                    conn.execute("DELETE FROM symbols WHERE path = ?", (old_path,))
                    conn.execute(f"DELETE FROM {chunk_table} WHERE path = ?", (old_path,))
                    removed += 1
                    dirty = True

                if dirty or not self._root_hash or force:
                    root_hash = self._recompute_centrality_and_merkle(conn)
                else:
                    root_hash = self._root_hash

                file_count = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
                symbol_count = int(conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
                conn.commit()
            finally:
                conn.close()

            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._last_sync_ms = duration_ms
            return {
                "root_hash": root_hash,
                "file_count": file_count,
                "symbol_count": symbol_count,
                "added": added,
                "updated": updated,
                "removed": removed,
                "unchanged": unchanged,
                "cache_hits": cache_hits,
                "duration_ms": duration_ms,
            }

    def refresh_file(self, rel_path: str) -> dict[str, Any]:
        """Immediately update or delete a single file entry and recompute Merkle root."""
        clean = str(rel_path or "").strip().replace("\\", "/").lstrip("./")
        if not clean:
            return self.status()
        with self._lock:
            root_resolved = self.workspace.resolve(strict=False)
            fp = (root_resolved / clean).resolve(strict=False)
            conn = self._connect()
            try:
                rel_parts = tuple(p for p in clean.split("/") if p)
                if not fp.is_file() or not (fp == root_resolved or fp.is_relative_to(root_resolved)) or not self._is_indexable_file(fp, rel_parts):
                    chunk_table = "chunks_fts" if self._has_fts5 else "chunks_plain"
                    conn.execute("DELETE FROM files WHERE path = ?", (clean,))
                    conn.execute("DELETE FROM symbols WHERE path = ?", (clean,))
                    conn.execute(f"DELETE FROM {chunk_table} WHERE path = ?", (clean,))
                    root_hash = self._recompute_centrality_and_merkle(conn)
                    conn.commit()
                    return {"path": clean, "content_hash": None, "root_hash": root_hash, "removed": True}

                st = fp.stat()
                if st.st_size > _MAX_INDEX_FILE_BYTES:
                    return self.status()
                raw_bytes = fp.read_bytes()
                if b"\x00" in raw_bytes[:4096]:
                    return self.status()
                data = self._parse_and_extract(clean, raw_bytes, fp.suffix.lower())
                conn.execute(
                    """
                    INSERT OR REPLACE INTO content_cache
                    (content_hash, ext, line_count, summary, symbols_json, imports_json, simhash, chunks_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        data["content_hash"],
                        data["ext"],
                        data["line_count"],
                        data["summary"],
                        json.dumps(data["symbols"]),
                        json.dumps(data["imports"]),
                        data["simhash"],
                        json.dumps(data["chunks"]),
                    ),
                )
                self._write_file_index_rows(
                    conn,
                    clean,
                    int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))),
                    int(st.st_size),
                    data,
                )
                root_hash = self._recompute_centrality_and_merkle(conn)
                conn.commit()
                return {
                    "path": clean,
                    "content_hash": data["content_hash"],
                    "root_hash": root_hash,
                    "symbols": len(data["symbols"]),
                }
            finally:
                conn.close()

    def status(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                file_count = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
                symbol_count = int(conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
                chunk_table = "chunks_fts" if self._has_fts5 else "chunks_plain"
                chunk_count = int(conn.execute(f"SELECT COUNT(*) FROM {chunk_table}").fetchone()[0])
                row = conn.execute("SELECT value FROM meta WHERE key = 'root_hash'").fetchone()
                root_hash = str(row["value"]) if row else self._root_hash
                return {
                    "workspace": str(self.workspace),
                    "root_hash": root_hash,
                    "file_count": file_count,
                    "symbol_count": symbol_count,
                    "chunk_count": chunk_count,
                    "db_path": str(self.db_path),
                    "last_sync_ms": self._last_sync_ms,
                }
            finally:
                conn.close()

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 6,
        depth: str = "limbic",
        focus_files: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid FTS5 + exact symbol + SimHash + centrality search fused via RRF."""
        self.sync()
        terms = split_code_identifiers(query_text)
        if not terms:
            return []
        q_simhash = compute_simhash64(terms)
        focus_set = {str(p).replace("\\", "/").lstrip("./") for p in (focus_files or []) if p}

        with self._lock:
            conn = self._connect()
            try:
                # 1. Exact/substring symbol match list
                sym_ranks: dict[tuple[str, str, int], dict[str, Any]] = {}
                for row in conn.execute(
                    "SELECT s.path, s.name, s.kind, s.signature, s.start_line, s.end_line, f.content_hash, f.centrality, f.imports_json "
                    "FROM symbols s JOIN files f ON f.path = s.path"
                ).fetchall():
                    name_low = str(row["name"]).lower()
                    path_low = str(row["path"]).lower()
                    hit_cnt = sum(1 for t in terms if t in name_low or t in path_low)
                    if hit_cnt > 0:
                        k = (str(row["path"]), str(row["name"]), int(row["start_line"]))
                        sym_ranks[k] = {
                            "path": str(row["path"]),
                            "symbol": str(row["name"]),
                            "kind": str(row["kind"]),
                            "signature": str(row["signature"]),
                            "start_line": int(row["start_line"]),
                            "end_line": int(row["end_line"]),
                            "content_hash": str(row["content_hash"]),
                            "centrality": float(row["centrality"] or 1.0),
                            "imports": json.loads(row["imports_json"] or "[]"),
                            "raw_sym_score": hit_cnt * 2.0 + (2.0 if name_low in terms else 0.0) + float(row["centrality"] or 1.0) * 0.25,
                            "snippet": "",
                        }
                sorted_sym_keys = sorted(sym_ranks, key=lambda k: sym_ranks[k]["raw_sym_score"], reverse=True)

                # 2. FTS5 BM25 (or fallback) chunk search
                fts_hits: list[dict[str, Any]] = []
                if self._has_fts5:
                    fts_terms = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms[:12]))
                    if fts_terms:
                        try:
                            for row in conn.execute(
                                """
                                SELECT c.path, c.symbol, c.content, c.start_line, c.end_line, c.content_hash,
                                       bm25(chunks_fts, 2.0, 3.0, 2.0, 1.0) AS rank_score,
                                       f.centrality, f.imports_json
                                FROM chunks_fts c
                                LEFT JOIN files f ON f.path = c.path
                                WHERE chunks_fts MATCH ?
                                ORDER BY rank_score ASC
                                LIMIT 40
                                """,
                                (fts_terms,),
                            ).fetchall():
                                fts_hits.append(
                                    {
                                        "path": str(row["path"]),
                                        "symbol": str(row["symbol"] or ""),
                                        "kind": "chunk",
                                        "signature": "",
                                        "start_line": int(row["start_line"] or 1),
                                        "end_line": int(row["end_line"] or 1),
                                        "content_hash": str(row["content_hash"] or ""),
                                        "centrality": float(row["centrality"] or 1.0),
                                        "imports": json.loads(row["imports_json"] or "[]"),
                                        "snippet": str(row["content"] or "")[:750],
                                    }
                                )
                        except sqlite3.OperationalError:
                            pass
                else:
                    for row in conn.execute("SELECT path, symbol, code_tokens, content, start_line, end_line, content_hash FROM chunks_plain").fetchall():
                        tok_str = str(row["code_tokens"])
                        cnt = sum(1 for t in terms if t in tok_str)
                        if cnt > 0:
                            fts_hits.append(
                                {
                                    "path": str(row["path"]),
                                    "symbol": str(row["symbol"] or ""),
                                    "kind": "chunk",
                                    "signature": "",
                                    "start_line": int(row["start_line"] or 1),
                                    "end_line": int(row["end_line"] or 1),
                                    "content_hash": str(row["content_hash"] or ""),
                                    "centrality": 1.0,
                                    "imports": [],
                                    "snippet": str(row["content"] or "")[:750],
                                    "_cnt": cnt,
                                }
                            )
                    fts_hits.sort(key=lambda item: item.get("_cnt", 0), reverse=True)

                # 3. SimHash + centrality file ranking
                file_sim_rows = conn.execute(
                    "SELECT path, content_hash, simhash, centrality, summary, imports_json FROM files"
                ).fetchall()
                sim_ranked: list[tuple[float, Any]] = []
                for frow in file_sim_rows:
                    p = str(frow["path"])
                    sim = simhash_similarity(q_simhash, str(frow["simhash"]))
                    path_overlap = sum(1 for t in terms if t in p.lower())
                    score_f = sim + path_overlap * 0.25 + float(frow["centrality"] or 1.0) * 0.08
                    sim_ranked.append((score_f, frow))
                sim_ranked.sort(key=lambda x: x[0], reverse=True)

                # 4. Reciprocal Rank Fusion (RRF)
                fused: dict[tuple[str, str, int], dict[str, Any]] = {}

                def _merge_candidate(key: tuple[str, str, int], payload: dict[str, Any], rank: int, weight: float = 1.0) -> None:
                    rrf = weight / (60.0 + rank)
                    if key not in fused:
                        fused[key] = {**payload, "score": 0.0}
                    elif payload.get("snippet") and not fused[key].get("snippet"):
                        fused[key]["snippet"] = payload["snippet"]
                    fused[key]["score"] += rrf

                for rank, k in enumerate(sorted_sym_keys[:30]):
                    _merge_candidate(k, sym_ranks[k], rank, weight=1.35)

                for rank, item in enumerate(fts_hits[:30]):
                    k = (item["path"], item["symbol"], item["start_line"])
                    _merge_candidate(k, item, rank, weight=1.5)

                for rank, (_, frow) in enumerate(sim_ranked[:20]):
                    p = str(frow["path"])
                    k = (p, "", 1)
                    _merge_candidate(
                        k,
                        {
                            "path": p,
                            "symbol": "",
                            "kind": "file",
                            "signature": "",
                            "start_line": 1,
                            "end_line": 1,
                            "content_hash": str(frow["content_hash"]),
                            "centrality": float(frow["centrality"] or 1.0),
                            "imports": json.loads(frow["imports_json"] or "[]"),
                            "snippet": str(frow["summary"] or ""),
                        },
                        rank,
                        weight=0.75,
                    )

                for item in fused.values():
                    if item["path"] in focus_set:
                        item["score"] += 0.025
                    item["score"] = round(float(item["score"]) * (1.0 + min(0.25, float(item.get("centrality", 1.0)) * 0.05)), 5)

                ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
                selected = ranked[: max(1, int(top_k))]

                # Fill missing snippets from workspace if needed
                for hit in selected:
                    if not hit.get("snippet"):
                        try:
                            fp = self.workspace / hit["path"]
                            if fp.is_file():
                                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                                s_i = max(0, int(hit["start_line"]) - 1)
                                e_i = min(len(lines), max(s_i + 1, int(hit["end_line"])))
                                hit["snippet"] = "\n".join(lines[s_i : min(e_i, s_i + 24)])[:700]
                        except OSError:
                            pass

                # In cortex depth, optionally attach 1-hop import neighbors not already present
                if str(depth or "limbic").lower() == "cortex" and selected:
                    seen_paths = {h["path"] for h in selected}
                    all_paths = [str(r["path"]) for r in file_sim_rows]
                    for h in list(selected[:3]):
                        for imp in h.get("imports") or []:
                            imp_seg = str(imp).strip().lstrip("./").split("/")[-1].split(".")[-1].lower()
                            if len(imp_seg) < 2:
                                continue
                            for cand in all_paths:
                                if cand not in seen_paths and Path(cand).stem.lower() == imp_seg:
                                    seen_paths.add(cand)
                                    selected.append(
                                        {
                                            "path": cand,
                                            "symbol": "",
                                            "kind": "import_neighbor",
                                            "signature": "",
                                            "start_line": 1,
                                            "end_line": 1,
                                            "content_hash": "",
                                            "centrality": 1.0,
                                            "imports": [],
                                            "score": round(h["score"] * 0.55, 5),
                                            "snippet": f"Imported by {h['path']} ({imp})",
                                        }
                                    )
                                    if len(selected) >= max(top_k + 3, 12):
                                        return selected
                return selected
            finally:
                conn.close()

    def build_repo_map(
        self,
        *,
        focus_query: str = "",
        max_chars: int = 2400,
        max_files: int = 24,
    ) -> str:
        """Build a deterministic, Merkle-stamped structural RepoMap for prompt caching."""
        sync_stats = self.sync()
        root_hash = sync_stats["root_hash"]
        file_count = sync_stats["file_count"]
        symbol_count = sync_stats["symbol_count"]
        header = f"[Workspace RepoMap · merkle:{root_hash[:12]} · {file_count} files · {symbol_count} symbols]"
        if file_count == 0:
            return f"{header}\n(No indexable workspace source files found.)"

        focus_terms = set(split_code_identifiers(focus_query)) if focus_query else set()
        with self._lock:
            conn = self._connect()
            try:
                file_rows = conn.execute(
                    "SELECT path, content_hash, line_count, centrality FROM files ORDER BY centrality DESC, path ASC"
                ).fetchall()
                ranked_files = []
                for row in file_rows:
                    p = str(row["path"])
                    cent = float(row["centrality"] or 1.0)
                    boost = 0.0
                    if focus_terms:
                        p_toks = set(split_code_identifiers(p))
                        boost = len(p_toks & focus_terms) * 2.5
                    ranked_files.append((cent + boost, p, str(row["content_hash"])[:8], int(row["line_count"])))
                ranked_files.sort(key=lambda item: (-item[0], item[1]))

                lines_out: list[str] = [header]
                cur_len = len(header)
                for _, p, shash, lcnt in ranked_files[: max(1, max_files)]:
                    syms = conn.execute(
                        "SELECT name, signature, start_line, end_line FROM symbols WHERE path = ? ORDER BY start_line ASC LIMIT 10",
                        (p,),
                    ).fetchall()
                    sym_str = ", ".join(
                        f"{r['name']}{r['signature']}[L{r['start_line']}-{r['end_line']}]"
                        for r in syms
                    )
                    entry = f"- {p} ({lcnt}L, #{shash})" + (f": {sym_str}" if sym_str else "")
                    if cur_len + len(entry) + 1 > max_chars:
                        break
                    lines_out.append(entry)
                    cur_len += len(entry) + 1
                return "\n".join(lines_out)
            finally:
                conn.close()

    def assemble_context_for_prompt(
        self,
        query_text: str,
        *,
        depth: str = "limbic",
        attached_files: list[str] | None = None,
    ) -> dict[str, Any]:
        """Assemble Triune-tier-budgeted RepoMap + hybrid search context for prompts."""
        tier = str(depth or "limbic").lower()
        if tier not in _DEPTH_BUDGETS:
            tier = "limbic"
        char_budget, top_k = _DEPTH_BUDGETS[tier]

        stats = self.sync()
        map_budget = max(450, int(char_budget * 0.55))
        repo_map = self.build_repo_map(focus_query=query_text, max_chars=map_budget, max_files=top_k * 3)
        hits = self.query(query_text, top_k=top_k, depth=tier, focus_files=attached_files)

        parts: list[str] = [repo_map]
        rem_chars = max(0, char_budget - len(repo_map))
        if hits and rem_chars > 140:
            hit_lines: list[str] = ["[Relevant Code Symbols]"]
            for h in hits:
                label = f"{h['path']}:{h['start_line']}-{h['end_line']}" + (
                    f" ({h['symbol']})" if h.get("symbol") else ""
                )
                snip = " ".join(str(h.get("snippet") or "").splitlines()[:4]).strip()[:220]
                line = f"- {label}: {snip}" if snip else f"- {label}"
                if len(line) + 1 > rem_chars:
                    break
                hit_lines.append(line)
                rem_chars -= len(line) + 1
            if len(hit_lines) > 1:
                parts.append("\n".join(hit_lines))

        return {
            "root_hash": stats["root_hash"],
            "repo_map": repo_map,
            "hits": hits,
            "formatted_context": "\n\n".join(parts),
            "stats": stats,
        }
