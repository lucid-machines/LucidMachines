"""Materialize a bounded text corpus without changing the running training source."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def cache_text(repo, config, split, column, limit, token):
    from datasets import load_dataset

    directory = Path("datasets")
    directory.mkdir(exist_ok=True)
    if directory.resolve().parent != Path.cwd().resolve():
        raise ValueError("Use a workspace-local datasets folder.")
    identity = json.dumps([repo, config, split, column, limit]).encode()
    key = hashlib.sha256(identity).hexdigest()[:16]
    target = directory / f"hf-{repo.split('/')[-1][:48]}-{key}.jsonl"
    if target.is_symlink():
        raise ValueError("Invalid cache path.")
    if target.is_file():
        with target.open("rb") as src:
            return target, sum(1 for _ in src), True
    rows = load_dataset(repo, name=config or None, split=split, streaming=True, token=token or False)
    count = 0
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as out:
            for row in rows:
                if not column:
                    column = next((k for k in ("text", "content", "story", "document", "code") if k in row), None)
                if not column or column not in row:
                    raise ValueError("Specify an existing text column.")
                value = row[column]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Expected a non-empty text column.")
                line = (json.dumps({"text": value}, ensure_ascii=False) + "\n").encode()
                if out.tell() + len(line) > 32 * 1024 * 1024:
                    raise ValueError("Text exceeds 32 MiB. Choose fewer rows.")
                out.write(line)
                count += 1
                if count == limit:
                    break
        if not count:
            raise ValueError("No rows in this split.")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target, count, False
