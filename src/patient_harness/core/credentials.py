"""Layered, chmod-0600 safe user CredentialStore for Second Look.

Lookup precedence (highest -> lowest):
  1. ``os.environ``
  2. Project-local ``.env`` (gitignored)
  3. Dedicated user vault ``~/.config/second-look/credentials.env`` (dir 0700, file 0600)
  4. Legacy read-fallback vault ``~/.config/patient-frontier-harness/credentials.env`` (dir 0700, file 0600)
  5. ``~/.env`` (Antigravity standard genomics convention)

SECURITY INVARIANT:
  - Raw API key values are NEVER printed, logged, or placed in KeyStatus objects.
  - Every loaded secret value is registered with ``log_redactor`` so it is automatically
    scrubbed from logs, redacted payloads, error strings, and workspace leak scans.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Mapping, Optional, Sequence

from patient_harness.core.io_utils import atomic_write_text

USER_VAULT_REL_PATH = Path(".config") / "second-look" / "credentials.env"
LEGACY_USER_VAULT_REL_PATH = Path(".config") / "patient-frontier-harness" / "credentials.env"
DEFAULT_VAULT_PATH: Path = Path.home() / USER_VAULT_REL_PATH
USER_VAULT_PATH: Path = DEFAULT_VAULT_PATH
LEGACY_USER_VAULT_PATH: Path = Path.home() / LEGACY_USER_VAULT_REL_PATH
USER_HOME_ENV_PATH: Path = Path.home() / ".env"

_VALID_KEY_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,127}$")
_SECRET_KEY_NAME_RE = re.compile(r"(?:_API_KEY|_TOKEN|_SECRET|_PASSWORD)$")
_ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")

# Canonical aliases checked only when the primary key name is absent within a layer.
_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "ALPHAGENOME_API_KEY": ("ALPHA_GENOME_API_KEY",),
}
_EXTRA_ENV_SECRET_NAMES: frozenset[str] = frozenset(
    {"GOOGLE_API_KEY", "HF_TOKEN", "HARNESS_HUMAN_APPROVAL_TOKEN"}
)


@dataclass(frozen=True)
class CredentialSpec:
    """Metadata describing a supported external service API key (never holds a secret)."""

    name: str
    service: str
    description: str
    signup_url: str
    optional: bool = False


@dataclass(frozen=True)
class KeyStatus:
    """Safe status record for a credential — NEVER stores or exposes raw key values."""

    name: str
    present: bool
    source: str
    description: str
    signup_url: str
    optional: bool = False

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "present": self.present,
            "source": self.source,
            "description": self.description,
            "signup_url": self.signup_url,
            "optional": self.optional,
        }


KNOWN_CREDENTIALS: dict[str, CredentialSpec] = {
    "FDA_API_KEY": CredentialSpec(
        name="FDA_API_KEY",
        service="openFDA",
        description="openFDA Drug Label & FAERS adverse-event API (120k req/day, 4 req/s)",
        signup_url="https://open.fda.gov/apis/authentication/",
        optional=False,
    ),
    "ALPHAGENOME_API_KEY": CredentialSpec(
        name="ALPHAGENOME_API_KEY",
        service="Google DeepMind AlphaGenome",
        description="Google DeepMind AlphaGenome regulatory/splice variant scoring (non-commercial research)",
        signup_url="https://deepmind.google.com/science/alphagenome",
        optional=False,
    ),
    "NCBI_API_KEY": CredentialSpec(
        name="NCBI_API_KEY",
        service="NCBI E-utilities",
        description="NCBI E-utilities PubMed, ClinVar & dbSNP API (upgrades limit from 3 to 10 req/s)",
        signup_url="https://account.ncbi.nlm.nih.gov/settings/",
        optional=False,
    ),
    "OPENALEX_API_KEY": CredentialSpec(
        name="OPENALEX_API_KEY",
        service="OpenAlex",
        description="OpenAlex scholarly literature, abstract & citation graph API (10 req/s)",
        signup_url="https://openalex.org/settings/api",
        optional=False,
    ),
    "MOONSHOT_API_KEY": CredentialSpec(
        name="MOONSHOT_API_KEY",
        service="Moonshot / Kimi Platform",
        description="Optional Moonshot/Kimi Platform API key for headless batch/CI automation",
        signup_url="https://platform.moonshot.ai/",
        optional=True,
    ),
    "OPENAI_API_KEY": CredentialSpec(
        name="OPENAI_API_KEY",
        service="OpenAI Direct API",
        description="Optional OpenAI API key for direct GPT/o-series runs without CLI installation (also honors OPENAI_BASE_URL)",
        signup_url="https://platform.openai.com/api-keys",
        optional=True,
    ),
    "ANTHROPIC_API_KEY": CredentialSpec(
        name="ANTHROPIC_API_KEY",
        service="Anthropic Direct API",
        description="Optional Anthropic API key for direct Claude runs without CLI installation",
        signup_url="https://console.anthropic.com/settings/keys",
        optional=True,
    ),
    "GEMINI_API_KEY": CredentialSpec(
        name="GEMINI_API_KEY",
        service="Google Gemini Direct API",
        description="Optional Google Gemini API key for direct Gemini runs without CLI installation (also falls back to GOOGLE_API_KEY)",
        signup_url="https://aistudio.google.com/apikey",
        optional=True,
    ),
    "TRIANGLE_API_KEY": CredentialSpec(
        name="TRIANGLE_API_KEY",
        service="Triangle Open Data",
        description="Optional Triangle Open Data Board API key for Stage 7D human-gated publishing",
        signup_url="https://www.trianglehealth.com",
        optional=True,
    ),
    "ONCOKB_API_KEY": CredentialSpec(
        name="ONCOKB_API_KEY",
        service="MSKCC OncoKB",
        description=(
            "Optional MSKCC OncoKB API token for therapeutic/resistance evidence levels "
            "(non-commercial research use only; terms: https://www.oncokb.org/terms)"
        ),
        signup_url="https://www.oncokb.org/apiAccess",
        optional=True,
    ),
    "NCI_TRIALS_API_KEY": CredentialSpec(
        name="NCI_TRIALS_API_KEY",
        service="NCI Clinical Trials Search API",
        description=(
            "Optional NCI Clinical Trials Search API v2 x-api-key for higher rate limits "
            "(works cleanly when unset for public trial queries)"
        ),
        signup_url="https://clinicaltrialsapi.cancer.gov/",
        optional=True,
    ),
}

KNOWN_CREDENTIAL_SPECS: dict[str, CredentialSpec] = KNOWN_CREDENTIALS

_VAULT_HEADER = (
    "# Second Look — User Credential Vault (chmod 0600)\n"
    "# Managed via `second-look keys init` and `second-look keys set <KEY_NAME>`.\n"
    "# NEVER commit this file or copy raw API keys into repositories, logs, or tests.\n"
)


def default_user_vault_path() -> Path:
    """Resolve the default user vault path dynamically from the active HOME directory."""
    return Path.home() / USER_VAULT_REL_PATH


def legacy_user_vault_path() -> Path:
    """Resolve the legacy pre-rename user vault path dynamically from the active HOME directory."""
    return Path.home() / LEGACY_USER_VAULT_REL_PATH


def default_home_env_path() -> Path:
    """Resolve the default ~/.env path dynamically from the active HOME directory."""
    return Path.home() / ".env"


def format_source_display(path: Path, *, project_root: Optional[Path] = None) -> str:
    """Format a credential file path safely without exposing local usernames."""
    resolved = path.expanduser()
    home = Path.home()
    try:
        rel_home = resolved.relative_to(home)
        return f"~/{rel_home.as_posix()}"
    except ValueError:
        pass
    if project_root is not None:
        try:
            rel_proj = resolved.relative_to(project_root)
            return rel_proj.as_posix()
        except ValueError:
            pass
    return resolved.name if resolved.name == ".env" else str(resolved)


def _strip_env_value(raw_val: str) -> str:
    """Parse a dotenv value, handling quotes, escape sequences, and trailing comments cleanly."""
    val = raw_val.strip()
    if not val:
        return ""
    if val[0] == '"':
        chars: list[str] = []
        i = 1
        closed = False
        while i < len(val):
            ch = val[i]
            if ch == "\\" and i + 1 < len(val):
                nxt = val[i + 1]
                if nxt in {'"', "\\"}:
                    chars.append(nxt)
                else:
                    chars.append(ch)
                    chars.append(nxt)
                i += 2
                continue
            if ch == '"':
                rest = val[i + 1 :].strip()
                if not rest or rest.startswith("#"):
                    closed = True
                break
            chars.append(ch)
            i += 1
        if closed:
            return "".join(chars).strip()
    elif val[0] == "'":
        close_idx = val.find("'", 1)
        if close_idx != -1:
            rest = val[close_idx + 1 :].strip()
            if not rest or rest.startswith("#"):
                return val[1:close_idx].strip()
    # Unquoted value: strip inline comment preceded by whitespace
    comment_match = re.search(r"\s+#.*$", val)
    if comment_match:
        val = val[: comment_match.start()].strip()
    return val


def parse_env_file(path: Path | str) -> dict[str, str]:
    """Read key=value pairs from a dotenv file (ignoring comments and empty placeholders)."""
    target = Path(path).expanduser()
    if not target.is_file():
        return {}
    result: dict[str, str] = {}
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENV_LINE_RE.match(line)
        if not match:
            continue
        key = match.group(1).strip()
        value = _strip_env_value(match.group(2))
        if value:
            result[key] = value
    return result


def _format_env_value(value: str) -> str:
    if any(ch in value for ch in (" ", "\t", "#", '"', "'", "\\")):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def _validate_key_name(name: str) -> str:
    cleaned = name.strip()
    if not _VALID_KEY_NAME_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid credential key name {name!r}: must match ^[A-Z][A-Z0-9_]{{1,127}}$"
        )
    return cleaned


def _validate_secret_value(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Credential value must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Credential value must be non-empty")
    if "\n" in cleaned or "\r" in cleaned:
        raise ValueError("Credential value must be single-line (newlines forbidden)")
    return cleaned


def _ensure_vault_dir(target: Path) -> None:
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    os.chmod(parent, 0o700)


def init_vault(path: Path | str | None = None) -> Path:
    """Create the user credential vault dir (0700) and file (0600) without overwriting existing keys."""
    target = Path(path).expanduser() if path is not None else default_user_vault_path()
    _ensure_vault_dir(target)
    if not target.exists():
        atomic_write_text(target, _VAULT_HEADER, mode=0o600)
    os.chmod(target, 0o600)
    return target


def set_key(name: str, value: str, path: Path | str | None = None) -> Path:
    """Atomically store or update a key in the chmod-0600 vault, preserving other keys without duplicates."""
    clean_name = _validate_key_name(name)
    clean_value = _validate_secret_value(value)
    target = Path(path).expanduser() if path is not None else default_user_vault_path()
    _ensure_vault_dir(target)

    existing_lines: list[str] = []
    if target.is_file():
        existing_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        existing_lines = _VAULT_HEADER.rstrip("\n").splitlines()

    formatted_entry = f"{clean_name}={_format_env_value(clean_value)}"
    new_lines: list[str] = []
    replaced = False

    for line in existing_lines:
        match = _ENV_LINE_RE.match(line)
        if match and match.group(1).strip() == clean_name:
            if not replaced:
                new_lines.append(formatted_entry)
                replaced = True
            # Drop any duplicate definitions of the same key
            continue
        new_lines.append(line)

    if not replaced:
        new_lines.append(formatted_entry)

    content = "\n".join(new_lines).rstrip("\n") + "\n"
    atomic_write_text(target, content, mode=0o600)
    os.chmod(target, 0o600)

    # Register newly saved value immediately with global redactor so it cannot leak.
    from patient_harness.core.log_redactor import register_runtime_secret

    register_runtime_secret(clean_value)
    return target


class CredentialStore:
    """Layered, read-safe credential store with automatic redactor registration."""

    def __init__(
        self,
        *,
        project_env_path: Optional[Path | str] = None,
        vault_path: Optional[Path | str] = None,
        legacy_vault_path: Optional[Path | str] = None,
        home_env_path: Optional[Path | str] = None,
        environ: Optional[Mapping[str, str]] = None,
        auto_register_redactor: bool = True,
    ) -> None:
        self._project_env_path = (
            Path(project_env_path).expanduser()
            if project_env_path is not None
            else (Path.cwd() / ".env")
        )
        self._vault_path = (
            Path(vault_path).expanduser() if vault_path is not None else default_user_vault_path()
        )
        if legacy_vault_path is not None:
            self._legacy_vault_path: Optional[Path] = Path(legacy_vault_path).expanduser()
        elif vault_path is None:
            self._legacy_vault_path = legacy_user_vault_path()
        else:
            # Explicit custom vault_path isolates callers/tests from host legacy vault files.
            self._legacy_vault_path = None
        self._home_env_path = (
            Path(home_env_path).expanduser()
            if home_env_path is not None
            else default_home_env_path()
        )
        self._environ = environ
        self._auto_register_redactor = auto_register_redactor

    @property
    def project_env_path(self) -> Path:
        return self._project_env_path

    @property
    def vault_path(self) -> Path:
        return self._vault_path

    @property
    def legacy_vault_path(self) -> Optional[Path]:
        return self._legacy_vault_path

    @property
    def home_env_path(self) -> Path:
        return self._home_env_path

    def _active_environ(self) -> Mapping[str, str]:
        return self._environ if self._environ is not None else os.environ

    def _layers(self) -> list[tuple[str, Mapping[str, str]]]:
        layers: list[tuple[str, Mapping[str, str]]] = [
            ("os.environ", self._active_environ()),
        ]
        # Only include project-local `.env` ahead of user vaults when it is distinct
        # from `~/.env` (so running from `$HOME` does not let `~/.env` shadow vaults).
        if self._project_env_path.resolve() != self._home_env_path.resolve():
            layers.append(
                (
                    format_source_display(self._project_env_path, project_root=self._project_env_path.parent),
                    parse_env_file(self._project_env_path),
                )
            )
        layers.append(
            (
                format_source_display(self._vault_path),
                parse_env_file(self._vault_path),
            )
        )
        if self._legacy_vault_path is not None and self._legacy_vault_path.resolve() != self._vault_path.resolve():
            layers.append(
                (
                    format_source_display(self._legacy_vault_path),
                    parse_env_file(self._legacy_vault_path),
                )
            )
        layers.append(
            (
                format_source_display(self._home_env_path),
                parse_env_file(self._home_env_path),
            )
        )
        return layers

    def _candidate_names(self, name: str) -> tuple[str, ...]:
        clean = name.strip()
        aliases = _KEY_ALIASES.get(clean, ())
        return (clean, *aliases)

    def _lookup_with_source(self, name: str) -> tuple[Optional[str], str]:
        candidates = self._candidate_names(name)
        for source_label, mapping in self._layers():
            for cand in candidates:
                raw = mapping.get(cand)
                if raw is not None:
                    val = str(raw).strip()
                    if val:
                        return val, source_label
        return None, "missing"

    def get_key(self, name: str) -> Optional[str]:
        """Return the highest-precedence non-empty value for `name`, registering it for redaction."""
        val, _ = self._lookup_with_source(name)
        if val and self._auto_register_redactor:
            from patient_harness.core.log_redactor import register_runtime_secret

            register_runtime_secret(val)
        return val

    def key_status(self, names: Optional[Sequence[str]] = None) -> list[KeyStatus]:
        """Return safe KeyStatus entries (presence, source, metadata) — NEVER raw values."""
        target_names = list(names) if names is not None else list(KNOWN_CREDENTIALS.keys())
        statuses: list[KeyStatus] = []
        for name in target_names:
            val, source = self._lookup_with_source(name)
            if val and self._auto_register_redactor:
                from patient_harness.core.log_redactor import register_runtime_secret

                register_runtime_secret(val)
            spec = KNOWN_CREDENTIALS.get(name)
            statuses.append(
                KeyStatus(
                    name=name,
                    present=val is not None,
                    source=source if val is not None else "missing",
                    description=spec.description if spec else "Custom credential",
                    signup_url=spec.signup_url if spec else "",
                    optional=spec.optional if spec else True,
                )
            )
        return statuses

    def init_vault(self, path: Path | str | None = None) -> Path:
        """Initialize the user vault file at chmod 0600 (dir 0700) without clobbering existing keys."""
        target = Path(path).expanduser() if path is not None else self._vault_path
        return init_vault(target)

    def set_key(self, name: str, value: str, path: Path | str | None = None) -> Path:
        """Atomically persist a key to the chmod-0600 vault."""
        target = Path(path).expanduser() if path is not None else self._vault_path
        return set_key(name, value, path=target)

    def get_all_loaded_secret_values(self) -> list[str]:
        """Collect all loaded secret values strictly for internal registration with `log_redactor`."""
        secrets: list[str] = []
        seen: set[str] = set()
        known_names = set(KNOWN_CREDENTIALS.keys()) | _EXTRA_ENV_SECRET_NAMES
        for aliases in _KEY_ALIASES.values():
            known_names.update(aliases)

        for source_label, mapping in self._layers():
            is_env = source_label == "os.environ"
            for key, raw_val in mapping.items():
                if not raw_val:
                    continue
                if key in known_names or (not is_env and _SECRET_KEY_NAME_RE.search(key)):
                    cleaned = str(raw_val).strip()
                    if len(cleaned) >= 6 and cleaned not in seen:
                        seen.add(cleaned)
                        secrets.append(cleaned)
        return secrets

    def __repr__(self) -> str:
        return (
            f"CredentialStore(vault={format_source_display(self._vault_path)!r}, "
            f"home_env={format_source_display(self._home_env_path)!r})"
        )


def get_default_credential_store() -> CredentialStore:
    """Return a default layered CredentialStore."""
    return CredentialStore()


__all__ = [
    "CredentialSpec",
    "CredentialStore",
    "DEFAULT_VAULT_PATH",
    "KNOWN_CREDENTIALS",
    "KNOWN_CREDENTIAL_SPECS",
    "KeyStatus",
    "LEGACY_USER_VAULT_PATH",
    "LEGACY_USER_VAULT_REL_PATH",
    "USER_HOME_ENV_PATH",
    "USER_VAULT_PATH",
    "USER_VAULT_REL_PATH",
    "default_home_env_path",
    "default_user_vault_path",
    "format_source_display",
    "get_default_credential_store",
    "init_vault",
    "legacy_user_vault_path",
    "parse_env_file",
    "set_key",
]
