"""Deterministic token-bucket rate limiter and allowlisted disk-cached read-only BioApiClient."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Mapping, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from patient_harness.core.credentials import CredentialStore
from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import redact_obj, redact_text, register_runtime_secret

# Strictly allowlisted core 11 read-only biomedical API hosts (Stage 3A/3B & Stage 5A on-demand hook).
ALLOWED_BIO_API_HOSTS: frozenset[str] = frozenset(
    {
        "eutils.ncbi.nlm.nih.gov",
        "www.ebi.ac.uk",
        "clinicaltrials.gov",
        "api.fda.gov",
        "rest.ensembl.org",
        "rest.uniprot.org",
        "gtexportal.org",
        "gnomad.broadinstitute.org",
        "api.platform.opentargets.org",
        "api.crossref.org",
        "api.openalex.org",
    }
)

# Official Google DeepMind AlphaGenome v2 & Atlas gRPC API endpoint.
ALPHAGENOME_GRPC_HOST = "gdmscience.googleapis.com"
ALPHAGENOME_GRPC_ADDRESS = "dns:///gdmscience.googleapis.com:443"

# Additional read-only Google DeepMind AlphaGenome API & web/terms hosts.
ALPHAGENOME_API_HOSTS: frozenset[str] = frozenset(
    {
        "gdmscience.googleapis.com",
        "deepmind.google.com",
        "alphagenome.google",
        "www.alphagenome.google",
        "api.alphagenome.google",
        "alphagenome.googleapis.com",
    }
)

# Additional read-only Wave 2 precision-oncology biomedical API hosts.
PRECISION_ONCOLOGY_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "civicdb.org",
        "api.cpicpgx.org",
        "api.clinpgx.org",
        "rest.ensembl.org",
        "www.cbioportal.org",
        "dailymed.nlm.nih.gov",
        "clinicaltrialsapi.cancer.gov",
        "www.oncokb.org",
    }
)

# Read-only GraphQL endpoints added by Wave 2 precision-oncology clients.
PRECISION_ONCOLOGY_GRAPHQL_HOSTS: frozenset[str] = frozenset({"civicdb.org"})

# Combined default allowlist used by BioApiClient and validate_bio_api_url.
DEFAULT_ALLOWED_BIO_API_HOSTS: frozenset[str] = (
    ALLOWED_BIO_API_HOSTS | ALPHAGENOME_API_HOSTS | PRECISION_ONCOLOGY_ALLOWED_HOSTS
)

# Read-only GraphQL endpoints permitted to accept HTTP POST with read-only GraphQL queries.
READONLY_GRAPHQL_HOSTS: frozenset[str] = (
    frozenset(
        {
            "gnomad.broadinstitute.org",
            "api.platform.opentargets.org",
        }
    )
    | PRECISION_ONCOLOGY_GRAPHQL_HOSTS
)

# Default conservative per-host rate limits (requests per second, unkeyed).
DEFAULT_HOST_RATES_PER_SEC: dict[str, float] = {
    "eutils.ncbi.nlm.nih.gov": 2.5,  # NCBI unkeyed ceiling < 3 req/s
    "www.ebi.ac.uk": 2.0,            # Europe PMC / ChEMBL <= 2 req/s
    "clinicaltrials.gov": 3.0,
    "api.fda.gov": 3.0,
    "rest.ensembl.org": 5.0,
    "rest.uniprot.org": 5.0,
    "gtexportal.org": 3.0,
    "gnomad.broadinstitute.org": 2.0,
    "api.platform.opentargets.org": 3.0,
    "api.crossref.org": 5.0,
    "api.openalex.org": 5.0,
    "api.alphagenome.google": 2.0,
    "alphagenome.googleapis.com": 2.0,
    "www.alphagenome.google": 2.0,
    "gdmscience.googleapis.com": 2.0,
    "alphagenome.google": 2.0,
    "deepmind.google.com": 2.0,
    "civicdb.org": 3.0,
    "api.cpicpgx.org": 3.0,
    "api.clinpgx.org": 2.0,
    "www.cbioportal.org": 3.0,
    "dailymed.nlm.nih.gov": 3.0,
    "clinicaltrialsapi.cancer.gov": 3.0,
    "www.oncokb.org": 3.0,
}

# Host rate limit upgrades when the corresponding API key is present in CredentialStore.
AUTHENTICATED_HOST_RATES_PER_SEC: dict[str, tuple[str, float]] = {
    "api.fda.gov": ("FDA_API_KEY", 4.0),
    "eutils.ncbi.nlm.nih.gov": ("NCBI_API_KEY", 10.0),
    "api.openalex.org": ("OPENALEX_API_KEY", 10.0),
    "clinicaltrialsapi.cancer.gov": ("NCI_TRIALS_API_KEY", 5.0),
}

# Host -> (credential_key_name, injection_mode, param_or_header_name)
HOST_AUTH_SPECS: dict[str, tuple[str, str, str]] = {
    "api.fda.gov": ("FDA_API_KEY", "query", "api_key"),
    "eutils.ncbi.nlm.nih.gov": ("NCBI_API_KEY", "query", "api_key"),
    "api.openalex.org": ("OPENALEX_API_KEY", "bearer_header", "Authorization"),
    "api.alphagenome.google": ("ALPHAGENOME_API_KEY", "header", "x-goog-api-key"),
    "alphagenome.googleapis.com": ("ALPHAGENOME_API_KEY", "header", "x-goog-api-key"),
    "gdmscience.googleapis.com": ("ALPHAGENOME_API_KEY", "header", "x-goog-api-key"),
    "clinicaltrialsapi.cancer.gov": ("NCI_TRIALS_API_KEY", "header", "x-api-key"),
    "www.oncokb.org": ("ONCOKB_API_KEY", "bearer_header", "Authorization"),
}

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {"api_key", "apikey", "key", "token", "access_token", "x-goog-api-key"}
)
_SENSITIVE_HEADER_KEYS: frozenset[str] = frozenset(
    {"authorization", "x-goog-api-key", "x-api-key", "api-key", "set-cookie", "cookie"}
)

DEFAULT_USER_AGENT = "second-look/2.0.0 (read-only biomedical grounding)"


class BioApiError(RuntimeError):
    """Base exception for read-only biomedical API client failures."""


class HostNotAllowedError(PermissionError):
    """Raised when a URL hostname is outside the strict biomedical API allowlist."""


class OfflineCacheMissError(BioApiError):
    """Raised in offline/CI mode when a request has no injected replay fixture or disk cache hit."""


class BioApiResponse(BaseModel):
    """Normalized cached/live HTTP response envelope returned by `BioApiClient`."""

    model_config = ConfigDict(extra="forbid")

    url: str
    method: str = "GET"
    status_code: int = 200
    headers: dict[str, str] = Field(default_factory=dict)
    text: str = ""
    json_data: Optional[Any] = None
    from_cache: bool = False
    cache_stale: bool = False
    cache_key: str = ""
    fetched_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def json(self) -> Any:
        if self.json_data is not None:
            return self.json_data
        return json.loads(self.text)


DEFAULT_CACHE_TTL_SECONDS: float = 86_400.0  # 24 hours
DEFAULT_HOST_CACHE_TTL_SECONDS: dict[str, float] = {
    "clinicaltrials.gov": 21_600.0,  # 6 hours for live trial recruiting status
    "clinicaltrialsapi.cancer.gov": 21_600.0,  # 6 hours for NCI trial status
}


def is_cached_response_stale(
    resp: BioApiResponse,
    path: Path,
    *,
    max_age_seconds: Optional[float],
) -> bool:
    """Return True if a disk-cached `BioApiResponse` has exceeded `max_age_seconds`."""
    if max_age_seconds is None or max_age_seconds < 0.0:
        return False
    fetched_dt: Optional[datetime] = None
    raw_ts = (resp.fetched_at_utc or "").strip()
    if raw_ts:
        try:
            parsed_dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
            fetched_dt = parsed_dt
        except ValueError:
            fetched_dt = None
    if fetched_dt is None:
        try:
            fetched_dt = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        except OSError:
            return True
    return (datetime.now(timezone.utc) - fetched_dt).total_seconds() > max_age_seconds


def strip_sensitive_query_params(url: str) -> str:
    """Return `url` with all sensitive query parameters (e.g., `api_key`, `apikey`) removed."""
    parsed = urlparse(url.strip())
    if not parsed.query:
        return url.strip()
    kept_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.strip().lower() not in _SENSITIVE_QUERY_KEYS
    ]
    return urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            parsed.params,
            urlencode(kept_pairs),
            "",
        )
    )


def sanitize_url_and_params(
    url: str,
    params: Optional[Mapping[str, Any]] = None,
) -> tuple[str, dict[str, Any]]:
    """Strip sensitive query params (`api_key`, `apikey`, tokens) from both URL and params dict."""
    clean_url = strip_sensitive_query_params(url)
    clean_params: dict[str, Any] = {}
    if params:
        for k, v in params.items():
            if str(k).strip().lower() in _SENSITIVE_QUERY_KEYS:
                continue
            if v is not None:
                clean_params[str(k)] = v
    return clean_url, clean_params


def normalize_url_with_params(
    url: str,
    params: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return a canonical URL with deterministically sorted query parameters."""
    parsed = urlparse(url.strip())
    query_pairs: list[tuple[str, str]] = []
    if parsed.query:
        for k, v in parse_qsl(parsed.query, keep_blank_values=True):
            query_pairs.append((k, v))
    if params:
        for k, v in params.items():
            if v is None:
                continue
            if isinstance(v, (list, tuple)):
                for item in v:
                    query_pairs.append((str(k), str(item)))
            else:
                query_pairs.append((str(k), str(v)))
    query_pairs.sort(key=lambda pair: (pair[0], pair[1]))
    normalized_query = urlencode(query_pairs)
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path,
            parsed.params,
            normalized_query,
            "",
        )
    )


def validate_bio_api_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_BIO_API_HOSTS,
) -> str:
    """Validate scheme and hostname against `allowed_hosts`; return normalized hostname."""
    if not url or not isinstance(url, str):
        raise HostNotAllowedError("Bio-API URL must be a non-empty string")
    parsed = urlparse(url.strip())
    safe_url = redact_text(strip_sensitive_query_params(url))
    if parsed.scheme.lower() != "https":
        raise HostNotAllowedError(
            f"Unsupported Bio-API URL scheme {parsed.scheme!r} for URL {safe_url!r} (only 'https' is permitted)"
        )
    if parsed.username or parsed.password:
        raise HostNotAllowedError("URLs containing embedded userinfo credentials are forbidden")
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname or hostname not in allowed_hosts:
        raise HostNotAllowedError(
            f"Bio-API hostname {hostname!r} is not in strict allowlist ({sorted(allowed_hosts)})"
        )
    return hostname


def build_cache_key(
    method: str,
    url: str,
    *,
    params: Optional[Mapping[str, Any]] = None,
    json_body: Optional[Mapping[str, Any]] = None,
) -> str:
    """Compute a deterministic SHA-256 cache key strictly from the SANITIZED URL/params (no API keys)."""
    clean_url, clean_params = sanitize_url_and_params(url, params=params)
    norm_url = normalize_url_with_params(clean_url, params=clean_params)
    body_str = (
        json.dumps(json_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if json_body is not None
        else ""
    )
    payload = f"{method.upper()}|{norm_url}|{body_str}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class TokenBucketRateLimiter:
    """Deterministic per-host token-bucket rate limiter with optional cross-process `fcntl.flock`.

    Supports injectable `clock` and `sleeper` callables for fast, deterministic offline testing.
    """

    def __init__(
        self,
        *,
        host_rates: Optional[Mapping[str, float]] = None,
        default_rate_per_sec: float = 3.0,
        burst_capacity: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        lock_dir: Optional[str | Path] = None,
    ) -> None:
        if not math.isfinite(default_rate_per_sec) or default_rate_per_sec <= 0:
            raise ValueError("default_rate_per_sec must be finite and > 0")
        if not math.isfinite(burst_capacity) or burst_capacity < 1.0:
            raise ValueError("burst_capacity must be finite and >= 1.0")
        self._rates: dict[str, float] = dict(DEFAULT_HOST_RATES_PER_SEC)
        if host_rates:
            for host, rate in host_rates.items():
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError(f"Rate for host '{host}' must be finite and > 0, got {rate}")
                self._rates[host.lower()] = float(rate)
        self._default_rate = float(default_rate_per_sec)
        self._capacity = float(burst_capacity)
        self._clock = clock
        self._sleeper = sleeper
        self._lock_dir = Path(lock_dir) if lock_dir is not None else None
        self._registry_lock = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}
        # host -> (tokens, last_refill_ts)
        self._buckets: dict[str, tuple[float, float]] = {}

    def _lock_for_host(self, norm_host: str) -> threading.Lock:
        with self._registry_lock:
            lock = self._host_locks.get(norm_host)
            if lock is None:
                lock = threading.Lock()
                self._host_locks[norm_host] = lock
            return lock

    def rate_for(self, host: str) -> float:
        return self._rates.get(host.lower(), self._default_rate)

    def acquire(self, host: str, tokens: float = 1.0) -> float:
        """Consume `tokens` for `host`, sleeping deterministically if needed; returns waited seconds."""
        if not math.isfinite(tokens) or tokens <= 0:
            raise ValueError("tokens must be finite and > 0")
        norm_host = host.lower()
        rate = self.rate_for(norm_host)
        capacity = max(self._capacity, tokens)

        with self._lock_for_host(norm_host):
            if self._lock_dir is not None:
                return self._acquire_cross_process(norm_host, rate, capacity, tokens)
            return self._acquire_in_memory(norm_host, rate, capacity, tokens)

    def _acquire_in_memory(
        self,
        host: str,
        rate: float,
        capacity: float,
        tokens: float,
    ) -> float:
        now = self._clock()
        cur_tokens, last_ts = self._buckets.get(host, (capacity, now))
        elapsed = max(0.0, now - last_ts)
        refilled = min(capacity, cur_tokens + elapsed * rate)

        wait_s = 0.0
        if refilled >= tokens:
            remaining = refilled - tokens
            self._buckets[host] = (remaining, now)
            return 0.0

        deficit = tokens - refilled
        wait_s = deficit / rate
        self._sleeper(wait_s)
        after = self._clock()
        # Advance cleanly even when tests inject a manual clock that sleeper advances (or doesn't).
        effective_now = max(after, now + wait_s)
        self._buckets[host] = (0.0, effective_now)
        return wait_s

    def _acquire_cross_process(
        self,
        host: str,
        rate: float,
        capacity: float,
        tokens: float,
    ) -> float:
        assert self._lock_dir is not None
        self._lock_dir.mkdir(parents=True, exist_ok=True)
        safe_name = hashlib.sha256(host.encode("utf-8")).hexdigest()[:16]
        state_path = self._lock_dir / f"bucket_{safe_name}.json"

        with state_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.seek(0)
                raw = fh.read().strip()
                now = self._clock()
                if raw:
                    try:
                        data = json.loads(raw)
                        if isinstance(data, Mapping):
                            cur_tokens = float(data.get("tokens", capacity))
                            last_ts = float(data.get("last_ts", now))
                            if not (math.isfinite(cur_tokens) and math.isfinite(last_ts)):
                                cur_tokens, last_ts = capacity, now
                        else:
                            cur_tokens, last_ts = capacity, now
                    except (ValueError, TypeError):
                        cur_tokens, last_ts = capacity, now
                else:
                    cur_tokens, last_ts = capacity, now

                elapsed = max(0.0, now - last_ts)
                refilled = min(capacity, cur_tokens + elapsed * rate)
                wait_s = 0.0
                if refilled >= tokens:
                    remaining = refilled - tokens
                    new_ts = now
                else:
                    deficit = tokens - refilled
                    wait_s = deficit / rate
                    self._sleeper(wait_s)
                    new_ts = max(self._clock(), now + wait_s)
                    remaining = 0.0

                fh.seek(0)
                fh.truncate()
                fh.write(json.dumps({"tokens": remaining, "last_ts": new_ts}))
                fh.flush()
                os.fsync(fh.fileno())
                return wait_s
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


_GQL_STR_OR_COMMENT_RE = re.compile(
    r'"""(?:\\.|[^\\])*?"""|"(?:\\.|[^"\\\r\n])*"|#[^\r\n]*'
)
_GQL_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[{}()]")


def _is_readonly_graphql_query(json_body: Mapping[str, Any]) -> bool:
    query = str(json_body.get("query") or "").strip()
    if not query:
        return False
    # Strip GraphQL comments and string literals before scanning top-level operations.
    stripped = _GQL_STR_OR_COMMENT_RE.sub(" ", query)
    brace_depth = 0
    paren_depth = 0
    expect_fragment_name = False
    expect_fragment_on = False
    expect_fragment_type = False
    saw_operation_or_shorthand = False

    for match in _GQL_TOKEN_RE.finditer(stripped):
        tok = match.group(0)
        if tok == "{":
            if brace_depth == 0 and paren_depth == 0:
                saw_operation_or_shorthand = True
            brace_depth += 1
            continue
        if tok == "}":
            brace_depth = max(0, brace_depth - 1)
            continue
        if tok == "(":
            paren_depth += 1
            continue
        if tok == ")":
            paren_depth = max(0, paren_depth - 1)
            continue
        if brace_depth != 0 or paren_depth != 0:
            continue

        low = tok.lower()
        if expect_fragment_name:
            expect_fragment_name = False
            expect_fragment_on = True
            continue
        if expect_fragment_on:
            expect_fragment_on = False
            expect_fragment_type = low == "on"
            continue
        if expect_fragment_type:
            expect_fragment_type = False
            continue

        if low == "fragment":
            expect_fragment_name = True
            continue
        if low in {"mutation", "subscription"}:
            return False
        if low == "query":
            saw_operation_or_shorthand = True

    return saw_operation_or_shorthand


class BioApiClient:
    """Allowlisted, rate-limited, disk-cached, read-only HTTP client for biomedical APIs.

    Features:
      - Enforces strict hostname allowlist (`ALLOWED_BIO_API_HOSTS`).
      - Read-only enforcement: permits `GET` on all allowlisted hosts and read-only GraphQL `POST`
        only on `READONLY_GRAPHQL_HOSTS` (`gnomad.broadinstitute.org`, `api.platform.opentargets.org`).
      - Deterministic disk cache (`cache_dir`) + in-memory replay fixture injection for 100% offline CI.
      - Honors `NO_NETWORK=1` automatically to prevent accidental network egress during tests.
      - Exponential backoff + `Retry-After` handling on HTTP 429/5xx when live HTTP is enabled.
    """

    def __init__(
        self,
        *,
        cache_dir: Optional[str | Path] = None,
        cache_ttl_seconds: Optional[float] = DEFAULT_CACHE_TTL_SECONDS,
        host_cache_ttl_seconds: Optional[Mapping[str, Optional[float]]] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_BIO_API_HOSTS,
        credential_store: Optional[CredentialStore] = None,
        replay_cache: Optional[Mapping[str, Any]] = None,
        offline_only: Optional[bool] = None,
        timeout_s: float = 20.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.5,
        max_retry_delay_s: float = 60.0,
        user_agent: str = DEFAULT_USER_AGENT,
        http_client: Optional[httpx.Client] = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_ttl_seconds: Optional[float] = (
            float(cache_ttl_seconds) if cache_ttl_seconds is not None else None
        )
        merged_ttls: dict[str, Optional[float]] = dict(DEFAULT_HOST_CACHE_TTL_SECONDS)
        if host_cache_ttl_seconds:
            for host, ttl_val in host_cache_ttl_seconds.items():
                merged_ttls[str(host).lower()] = float(ttl_val) if ttl_val is not None else None
        self.host_cache_ttl_seconds = merged_ttls
        self.credential_store = credential_store if credential_store is not None else CredentialStore()
        if rate_limiter is not None:
            self.rate_limiter = rate_limiter
        else:
            effective_rates = dict(DEFAULT_HOST_RATES_PER_SEC)
            for host, (key_name, boosted_rate) in AUTHENTICATED_HOST_RATES_PER_SEC.items():
                if self.credential_store.get_key(key_name):
                    effective_rates[host] = boosted_rate
            self.rate_limiter = TokenBucketRateLimiter(host_rates=effective_rates)
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts)
        self.offline_only = (
            bool(offline_only)
            if offline_only is not None
            else (os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"})
        )
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = float(backoff_base_s)
        self.max_retry_delay_s = max(0.0, float(max_retry_delay_s))
        self.user_agent = user_agent
        self._http_client = http_client
        self._sleeper = sleeper
        self._replay: dict[str, BioApiResponse] = {}
        self.network_calls_made: int = 0

        if replay_cache:
            for key, payload in replay_cache.items():
                self.register_fixture(key, payload)

    def effective_host_rate(self, host: str) -> float:
        """Return the active requests-per-second rate limit for `host`."""
        return self.rate_limiter.rate_for(host)

    def close(self) -> None:
        """Close the attached `httpx.Client`, if any."""
        if self._http_client is not None:
            close_fn = getattr(self._http_client, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> "BioApiClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _inject_host_auth(
        self,
        hostname: str,
        sanitized_params: Mapping[str, Any],
        req_headers: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Inject per-host API credentials ONLY for outbound live HTTP calls (never into cache keys)."""
        live_params = dict(sanitized_params)
        live_headers = dict(req_headers)
        spec = HOST_AUTH_SPECS.get(hostname)
        if spec is None:
            return live_params, live_headers
        key_name, mode, field_name = spec
        secret = self.credential_store.get_key(key_name)
        if not secret:
            return live_params, live_headers
        register_runtime_secret(secret)
        if mode == "query":
            live_params[field_name] = secret
        elif mode == "bearer_header":
            if not any(k.lower() == "authorization" for k in live_headers):
                live_headers["Authorization"] = f"Bearer {secret}"
        elif mode == "header":
            if not any(k.lower() == field_name.lower() for k in live_headers):
                live_headers[field_name] = secret
        return live_params, live_headers

    def register_fixture(
        self,
        url_or_key: str,
        payload: Any,
        *,
        method: str = "GET",
        params: Optional[Mapping[str, Any]] = None,
        json_body: Optional[Mapping[str, Any]] = None,
        status_code: int = 200,
        headers: Optional[Mapping[str, str]] = None,
    ) -> str:
        """Register an offline mock/replay fixture keyed by canonical request or explicit URL."""
        if isinstance(payload, BioApiResponse):
            resp = payload.model_copy(update={"from_cache": True})
        elif isinstance(payload, str):
            parsed_json: Optional[Any] = None
            try:
                parsed_json = json.loads(payload)
            except ValueError:
                parsed_json = None
            resp = BioApiResponse(
                url=url_or_key,
                method=method.upper(),
                status_code=status_code,
                headers=dict(headers or {}),
                text=payload,
                json_data=parsed_json,
                from_cache=True,
            )
        else:
            serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            resp = BioApiResponse(
                url=url_or_key,
                method=method.upper(),
                status_code=status_code,
                headers=dict(headers or {"content-type": "application/json"}),
                text=serialized,
                json_data=payload,
                from_cache=True,
            )

        # Store under exact sanitized cache key; allow norm_url lookup for GET replay convenience
        if url_or_key.startswith(("http://", "https://")):
            clean_url, clean_params = sanitize_url_and_params(url_or_key, params=params)
            norm_url = normalize_url_with_params(clean_url, params=clean_params)
            ck = build_cache_key(method, clean_url, params=clean_params, json_body=json_body)
            stored = resp.model_copy(update={"url": norm_url, "cache_key": ck})
            self._replay[ck] = stored
            if method.upper() == "GET" and json_body is None:
                self._replay[norm_url] = stored
            return ck

        stored = resp.model_copy(update={"cache_key": url_or_key})
        self._replay[url_or_key] = stored
        return url_or_key

    def _disk_cache_path(self, cache_key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{cache_key}.json"

    def effective_cache_ttl(self, host: str) -> Optional[float]:
        """Return active disk-cache TTL (seconds) for `host`, or `None` if expiry is disabled."""
        h = host.strip().lower()
        if h in self.host_cache_ttl_seconds:
            return self.host_cache_ttl_seconds[h]
        return self.cache_ttl_seconds

    def _read_disk_cache(
        self,
        cache_key: str,
        *,
        max_age_seconds: Optional[float] = None,
        allow_stale: bool = False,
    ) -> Optional[BioApiResponse]:
        path = self._disk_cache_path(cache_key)
        if path is None or not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            resp = BioApiResponse.model_validate(raw)
        except (OSError, ValueError, TypeError, ValidationError):
            return None

        is_stale = is_cached_response_stale(resp, path, max_age_seconds=max_age_seconds)
        if is_stale and not allow_stale:
            return None

        return resp.model_copy(update={"from_cache": True, "cache_stale": is_stale})

    def _write_disk_cache(self, response: BioApiResponse) -> None:
        path = self._disk_cache_path(response.cache_key)
        if path is None:
            return
        atomic_write_json(path, response)

    def request(
        self,
        method: str,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        json_body: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: bool = True,
        max_age_seconds: Optional[float] = None,
        expect_json: bool = False,
    ) -> BioApiResponse:
        """Execute an allowlisted read-only request with replay/disk cache and rate limiting."""
        verb = method.strip().upper()
        hostname = validate_bio_api_url(url, allowed_hosts=self.allowed_hosts)

        if verb == "GET":
            pass
        elif verb == "POST":
            if hostname not in READONLY_GRAPHQL_HOSTS:
                raise PermissionError(
                    f"BioApiClient is strictly read-only: POST forbidden on non-GraphQL host {hostname!r}"
                )
            if not isinstance(json_body, Mapping) or not _is_readonly_graphql_query(json_body):
                raise PermissionError(
                    f"BioApiClient POST on {hostname!r} permits only read-only GraphQL query payloads"
                )
        else:
            raise PermissionError(
                f"BioApiClient is strictly read-only: HTTP method {verb!r} is forbidden"
            )

        # Compute sanitized URL & cache key strictly WITHOUT any API keys or secrets.
        sanitized_url, sanitized_params = sanitize_url_and_params(url, params=params)
        norm_url = normalize_url_with_params(sanitized_url, params=sanitized_params)
        cache_key = build_cache_key(
            verb, sanitized_url, params=sanitized_params, json_body=json_body
        )

        # 1. Check injected offline/CI replay fixtures first (exact cache_key, plus norm_url for GET).
        if use_cache:
            lookup_keys = (cache_key, norm_url) if (verb == "GET" and json_body is None) else (cache_key,)
            for lookup in lookup_keys:
                if lookup in self._replay:
                    return self._replay[lookup]
            ttl = self.effective_cache_ttl(hostname) if max_age_seconds is None else max_age_seconds
            cached = self._read_disk_cache(
                cache_key,
                max_age_seconds=ttl,
                allow_stale=self.offline_only,
            )
            if cached is not None:
                return cached

        # 2. Enforce offline mode strictly before touching sockets.
        if self.offline_only:
            raise OfflineCacheMissError(
                f"Offline mode active (NO_NETWORK=1 or offline_only=True): cache miss for {verb} {norm_url}"
            )

        # 3. Live allowlisted request with credential injection (live-only), rate limiter & backoff.
        base_headers = {"User-Agent": self.user_agent}
        if headers:
            base_headers.update({str(k): str(v) for k, v in headers.items()})
        live_params, req_headers = self._inject_host_auth(hostname, sanitized_params, base_headers)
        live_url = normalize_url_with_params(sanitized_url, params=live_params)

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self.rate_limiter.acquire(hostname)
            try:
                self.network_calls_made += 1
                if self._http_client is not None:
                    raw_resp = self._http_client.request(
                        verb,
                        live_url,
                        json=dict(json_body) if json_body is not None else None,
                        headers=req_headers,
                        timeout=self.timeout_s,
                        follow_redirects=False,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_s, follow_redirects=False) as client:
                        raw_resp = client.request(
                            verb,
                            live_url,
                            json=dict(json_body) if json_body is not None else None,
                            headers=req_headers,
                        )

                # Block redirects to non-allowlisted hostnames.
                if raw_resp.status_code in {301, 302, 303, 307, 308}:
                    location = raw_resp.headers.get("location", "")
                    if location:
                        validate_bio_api_url(location, allowed_hosts=self.allowed_hosts)
                    safe_loc = redact_text(strip_sensitive_query_params(location)) if location else ""
                    raise BioApiError(
                        f"Unhandled redirect ({raw_resp.status_code}) from {norm_url} to {safe_loc!r}"
                    )

                if raw_resp.status_code == 429 or 500 <= raw_resp.status_code < 600:
                    if attempt < self.max_retries:
                        retry_after = raw_resp.headers.get("Retry-After")
                        delay = min(self.backoff_base_s * (2**attempt), self.max_retry_delay_s)
                        if retry_after:
                            try:
                                ra_val = float(retry_after)
                                if math.isfinite(ra_val) and ra_val >= 0.0:
                                    delay = min(max(delay, ra_val), self.max_retry_delay_s)
                            except ValueError:
                                pass
                        self._sleeper(delay)
                        continue
                    raise BioApiError(
                        f"Bio-API HTTP {raw_resp.status_code} for {norm_url} after {self.max_retries + 1} attempts"
                    )

                if raw_resp.status_code >= 400:
                    safe_body = redact_text(raw_resp.text[:300])
                    raise BioApiError(
                        f"Bio-API HTTP {raw_resp.status_code} for {norm_url}: {safe_body}"
                    )

                parsed_json: Optional[Any] = None
                json_valid = False
                try:
                    parsed_json = raw_resp.json()
                    json_valid = True
                except ValueError:
                    parsed_json = None
                    json_valid = False

                if expect_json and not json_valid:
                    safe_body = redact_text(raw_resp.text[:300])
                    raise BioApiError(
                        f"Bio-API returned non-JSON HTTP {raw_resp.status_code} response for {norm_url}: {safe_body}"
                    )

                safe_resp_headers = {
                    k.lower(): redact_text(v)
                    for k, v in raw_resp.headers.items()
                    if k.lower() not in _SENSITIVE_HEADER_KEYS
                }
                safe_text = redact_text(raw_resp.text)
                safe_json = redact_obj(parsed_json) if json_valid else None
                result = BioApiResponse(
                    url=norm_url,
                    method=verb,
                    status_code=raw_resp.status_code,
                    headers=safe_resp_headers,
                    text=safe_text,
                    json_data=safe_json,
                    from_cache=False,
                    cache_key=cache_key,
                )
                if use_cache:
                    self._write_disk_cache(result)
                return result
            except (HostNotAllowedError, PermissionError):
                raise
            except (httpx.HTTPError, BioApiError) as exc:
                last_exc = exc
                if attempt < self.max_retries and isinstance(exc, httpx.HTTPError):
                    self._sleeper(min(self.backoff_base_s * (2**attempt), self.max_retry_delay_s))
                    continue
                safe_msg = redact_text(str(exc))
                raise BioApiError(f"Bio-API request failed for {norm_url}: {safe_msg}") from None

        safe_last = redact_text(str(last_exc)) if last_exc is not None else "unknown error"
        raise BioApiError(f"Bio-API request failed for {norm_url}: {safe_last}")

    def get(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: bool = True,
    ) -> BioApiResponse:
        return self.request("GET", url, params=params, headers=headers, use_cache=use_cache)

    def get_json(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: bool = True,
    ) -> Any:
        resp = self.request(
            "GET",
            url,
            params=params,
            headers=headers,
            use_cache=use_cache,
            expect_json=True,
        )
        try:
            return resp.json()
        except ValueError as exc:
            raise BioApiError(
                f"Bio-API returned invalid JSON for {resp.url}: {redact_text(str(exc))}"
            ) from None

    def post_graphql(
        self,
        url: str,
        query: str,
        *,
        variables: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: bool = True,
    ) -> Any:
        body: dict[str, Any] = {"query": query}
        if variables is not None:
            body["variables"] = dict(variables)
        resp = self.request(
            "POST",
            url,
            json_body=body,
            headers=headers,
            use_cache=use_cache,
            expect_json=True,
        )
        try:
            return resp.json()
        except ValueError as exc:
            raise BioApiError(
                f"Bio-API returned invalid GraphQL JSON for {resp.url}: {redact_text(str(exc))}"
            ) from None
