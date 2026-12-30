import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "embeddinggemma-2:270m"
DEFAULT_CONSOLIDATE_MODEL = "gemma3:1b"
MAX_INDEX_BATCH = 32
MAX_TEXT_CHARS = 6000


def base_url_from_env():
    base_url = os.environ.get("BAM_OLLAMA_URL", DEFAULT_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("Ollama URL must use HTTP on localhost or loopback")
    if parsed.username or "@" in parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("Ollama URL must not contain credentials or query data")
    return base_url


def model_from_env(name, default):
    model = os.environ.get(name, default).strip()
    if not model or len(model) > 128:
        raise ValueError(f"{name} must be a non-empty model name of at most 128 characters")
    return model


def request_json(endpoint, payload, timeout):
    if not math.isfinite(timeout) or timeout < 0.1 or timeout > 120:
        raise ValueError("local model timeout must be between 0.1 and 120 seconds")
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise ValueError(f"local model returned HTTP {response.status}")
            decoded = json.loads(response.read(16 * 1024 * 1024))
        if not isinstance(decoded, dict):
            raise ValueError("local model returned non-object JSON")
        return decoded
    except urllib.error.HTTPError as error:
        detail = error.read(1024).decode("utf-8", "replace").strip()
        raise ValueError(f"local model returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise ValueError(f"cannot reach local Ollama: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise ValueError("local model returned invalid JSON") from error


def embed_texts(texts, model, base_url=None, timeout=None):
    if not texts:
        return []
    if len(texts) > MAX_INDEX_BATCH:
        raise ValueError(f"embedding batch cannot exceed {MAX_INDEX_BATCH} texts")
    base_url = base_url or base_url_from_env()
    if timeout is None:
        timeout = float(os.environ.get("BAM_OLLAMA_TIMEOUT", "8"))
    payload = {
        "model": model,
        "input": [text[:MAX_TEXT_CHARS] for text in texts],
        "keep_alive": os.environ.get("BAM_OLLAMA_KEEP_ALIVE", "5m"),
    }
    result = request_json(f"{base_url}/api/embed", payload, timeout)
    vectors = result.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise ValueError("Ollama returned an unexpected embedding batch")
    normalized = []
    dimensions = None
    for vector in vectors:
        if not isinstance(vector, list) or not vector or len(vector) > 4096:
            raise ValueError("Ollama returned an invalid embedding vector")
        if dimensions is None:
            dimensions = len(vector)
        if len(vector) != dimensions:
            raise ValueError("Ollama returned inconsistent embedding dimensions")
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError) as error:
            raise ValueError("Ollama returned a non-numeric embedding value") from error
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Ollama returned a non-finite embedding value")
        normalized.append(values)
    return normalized
