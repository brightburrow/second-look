"""Multi-LLM 3-family router enforcing disjoint 3rd-family critique and `no_downgrade_pause`."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence, Union

import yaml
from pydantic import BaseModel, ConfigDict

from patient_harness.core.credentials import CredentialStore
from patient_harness.models.agy_cli import AgyCliAdapter
from patient_harness.models.base import (
    AdapterProfile,
    FailClosedAdapterError,
    LLMAdapter,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
)
from patient_harness.models.direct_api import (
    AnthropicDirectAdapter,
    GeminiDirectAdapter,
    OpenAiDirectAdapter,
)
from patient_harness.models.kimi_cli import KimiCodeCliAdapter
from patient_harness.models.kimi_platform import KimiPlatformApiAdapter

AdapterKey = Literal[
    "agy_cli",
    "kimi_code_cli",
    "kimi_platform_api",
    "openai_direct",
    "anthropic_direct",
    "gemini_direct",
]
DEFAULT_MAX_PACKET_BYTES: int = 20_480  # 20 KB hard ceiling for bounded reasoning micro-tasks
_OPENAI_SLUG_RE = re.compile(r"^(?:gpt-|chatgpt-|o[134](?:$|[-._]))")
_DEFAULT_DIRECT_MODELS: dict[AdapterKey, str] = {
    "gemini_direct": "gemini-4-neon",
    "anthropic_direct": "claude-opus-5-6",
    "openai_direct": "gpt-6.3-astra",
    "kimi_platform_api": "kimi-k3.1-pro",
}
_DIRECT_ADAPTER_FAMILY: dict[AdapterKey, ModelFamily] = {
    "gemini_direct": ModelFamily.GEMINI,
    "anthropic_direct": ModelFamily.CLAUDE,
    "openai_direct": ModelFamily.OPENAI,
    "kimi_platform_api": ModelFamily.KIMI,
}
_FAMILY_DIRECT_ADAPTER: dict[ModelFamily, AdapterKey] = {
    ModelFamily.GEMINI: "gemini_direct",
    ModelFamily.CLAUDE: "anthropic_direct",
    ModelFamily.OPENAI: "openai_direct",
    ModelFamily.KIMI: "kimi_platform_api",
}


class RoleBinding(BaseModel):
    """Concrete adapter + model + profile binding for a pipeline role."""

    model_config = ConfigDict(extra="forbid")

    adapter: AdapterKey
    model_slug: str
    family: ModelFamily
    effort: Optional[str] = None
    profile: AdapterProfile = AdapterProfile.PURE_TEXT_ZERO_TOOL
    allow_python_exec: bool = False
    stage: str = ""
    packet_cap_bytes: Optional[int] = None


class Stage4IdeationResult(BaseModel):
    """Output of Stage 4 parallel divergent ideation across Gemini and Kimi."""

    model_config = ConfigDict(extra="forbid")

    responses: dict[ModelFamily, ModelResponse]
    proposing_families: tuple[ModelFamily, ...]


DEFAULT_ROUTER_CONFIG: dict[str, Any] = {
    "default_mode": "single_model",
    "single_model_default": {
        "adapter": "agy_cli",
        "model_slug": "gemini-4-neon-xhigh",
        "family": "gemini",
        "profile": "PURE_TEXT_ZERO_TOOL",
        "stage": "stage4",
    },
    "on_quota_exhausted": "no_downgrade_pause",
    "max_packet_bytes": DEFAULT_MAX_PACKET_BYTES,
    "kimi_agent_file": "config/kimi_zero_tool_agent.md",
    "roles": {
        "stage4_gemini": {
            "adapter": "agy_cli",
            "model_slug": "gemini-4-neon-xhigh",
            "family": "gemini",
            "profile": "PURE_TEXT_ZERO_TOOL",
            "stage": "stage4",
        },
        "stage4_kimi": {
            "adapter": "kimi_code_cli",
            "model_slug": "kimi-code/k3.1-pro",
            "family": "kimi",
            "effort": "high",
            "profile": "PURE_TEXT_ZERO_TOOL",
            "stage": "stage4",
        },
        "stage4_kimi_batch": {
            "adapter": "kimi_platform_api",
            "model_slug": "kimi-k3.1-pro",
            "family": "kimi",
            "effort": "max",
            "profile": "PURE_TEXT_ZERO_TOOL",
            "stage": "stage4",
        },
        "stage6c_critic": {
            "adapter": "agy_cli",
            "model_slug": "claude-opus-5-5-high",
            "family": "claude",
            "profile": "SCOPED_READ_ONLY_INSPECTION",
            "allow_python_exec": False,
            "stage": "stage6c",
        },
        "stage6b_cleanroom": {
            "adapter": "agy_cli",
            "model_slug": "claude-sonnet-5-5-high",
            "family": "claude",
            "profile": "SCOPED_READ_ONLY_INSPECTION",
            "allow_python_exec": True,
            "stage": "stage6b",
        },
        "stage1b_ocr": {
            "adapter": "agy_cli",
            "model_slug": "gemini-helium-high",
            "family": "gemini",
            "profile": "SCOPED_READ_ONLY_INSPECTION",
            "allow_python_exec": False,
            "stage": "stage1b",
        },
        "stage5b_channel_c": {
            "adapter": "agy_cli",
            "model_slug": "gemini-helium-high",
            "family": "gemini",
            "profile": "PURE_TEXT_ZERO_TOOL",
            "stage": "stage5b",
        },
    },
}


def _coerce_family(value: Union[ModelFamily, str]) -> ModelFamily:
    if isinstance(value, ModelFamily):
        return value
    norm = str(value).strip().lower()
    try:
        return ModelFamily(norm)
    except ValueError as exc:
        raise ValueError(f"Unknown model family '{value}'; expected gemini, kimi, claude, or openai") from exc


def _infer_family_from_slug(slug: str) -> ModelFamily:
    s = (slug or "").strip().lower()
    if s.startswith("models/"):
        s = s[len("models/") :].strip()
    if s.startswith("gemini-"):
        return ModelFamily.GEMINI
    if s.startswith("claude-"):
        return ModelFamily.CLAUDE
    if s.startswith("kimi") or s.startswith("k3") or s.startswith("moonshot"):
        return ModelFamily.KIMI
    if _OPENAI_SLUG_RE.match(s):
        return ModelFamily.OPENAI
    raise ValueError(f"Cannot infer model family from slug '{slug}'")


def _normalize_adapter_key(raw: str) -> AdapterKey:
    norm = (raw or "").strip().lower()
    mapping: dict[str, AdapterKey] = {
        "agy": "agy_cli",
        "agy_cli": "agy_cli",
        "agycliadapter": "agy_cli",
        "kimi": "kimi_code_cli",
        "kimi_cli": "kimi_code_cli",
        "kimi_code": "kimi_code_cli",
        "kimi_code_cli": "kimi_code_cli",
        "kimicodecliadapter": "kimi_code_cli",
        "kimi_platform": "kimi_platform_api",
        "kimi_platform_api": "kimi_platform_api",
        "kimiplatformapiadapter": "kimi_platform_api",
        "openai": "openai_direct",
        "openai_direct": "openai_direct",
        "openaidirectadapter": "openai_direct",
        "anthropic": "anthropic_direct",
        "anthropic_direct": "anthropic_direct",
        "anthropicdirectadapter": "anthropic_direct",
        "gemini": "gemini_direct",
        "gemini_direct": "gemini_direct",
        "geminidirectadapter": "gemini_direct",
    }
    if norm not in mapping:
        raise ValueError(
            f"Unknown adapter '{raw}'; expected agy_cli, kimi_code_cli, kimi_platform_api, "
            "openai_direct, anthropic_direct, or gemini_direct"
        )
    return mapping[norm]


def _is_cli_binary_installed(binary: str, *, adapter_key: str) -> bool:
    if shutil.which(binary):
        return True
    if adapter_key == "kimi_code_cli" and binary == "kimi":
        candidates: list[Path] = []
        env_kimi_home = os.environ.get("KIMI_CODE_HOME")
        if env_kimi_home:
            candidates.append(Path(env_kimi_home) / "bin" / "kimi")
        candidates.append(Path.home() / ".kimi-code" / "bin" / "kimi")
        for cand in candidates:
            if cand.is_file() and os.access(cand, os.X_OK):
                return True
    return False


def _parse_role_binding(raw: Mapping[str, Any], default_stage: str = "") -> RoleBinding:
    slug = str(raw.get("model_slug") or raw.get("model") or "").strip()
    if not slug:
        raise ValueError(f"Role config missing 'model_slug'/'model': {raw}")
    adapter = _normalize_adapter_key(str(raw.get("adapter") or "agy_cli"))
    fam_raw = raw.get("family") or raw.get("model_family")
    family = _coerce_family(fam_raw) if fam_raw else _infer_family_from_slug(slug)
    effort = raw.get("effort") or raw.get("reasoning_effort")
    profile_raw = raw.get("profile") or AdapterProfile.PURE_TEXT_ZERO_TOOL.value
    profile = profile_raw if isinstance(profile_raw, AdapterProfile) else AdapterProfile(str(profile_raw))
    allow_py = bool(raw.get("allow_python_exec", False))
    stage = str(raw.get("stage") or default_stage)
    raw_cap = raw.get("packet_cap_bytes")
    packet_cap = (
        raw_cap
        if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap > 0
        else None
    )
    return RoleBinding(
        adapter=adapter,
        model_slug=slug,
        family=family,
        effort=str(effort) if effort is not None else None,
        profile=profile,
        allow_python_exec=allow_py,
        stage=stage,
        packet_cap_bytes=packet_cap,
    )


def _extract_quota_policy(config: Mapping[str, Any]) -> str:
    direct = config.get("on_quota_exhausted")
    if direct is not None:
        return str(direct).strip()
    for section_key in ("policy", "quota", "quota_policy", "defaults"):
        section = config.get(section_key)
        if isinstance(section, Mapping) and "on_quota_exhausted" in section:
            return str(section["on_quota_exhausted"]).strip()
    return "no_downgrade_pause"


def _validate_role_quota_policies(config: Mapping[str, Any]) -> None:
    single_default = config.get("single_model_default")
    if isinstance(single_default, Mapping) and "on_quota_exhausted" in single_default:
        pol = str(single_default["on_quota_exhausted"]).strip()
        if pol != "no_downgrade_pause":
            raise ValueError(
                f"single_model_default sets forbidden quota policy '{pol}'; "
                "only 'no_downgrade_pause' is permitted."
            )
    raw_roles = config.get("roles")
    if isinstance(raw_roles, Mapping):
        for role_name, spec in raw_roles.items():
            if isinstance(spec, Mapping) and "on_quota_exhausted" in spec:
                pol = str(spec["on_quota_exhausted"]).strip()
                if pol != "no_downgrade_pause":
                    raise ValueError(
                        f"Role '{role_name}' sets forbidden quota policy '{pol}'; "
                        "only 'no_downgrade_pause' is permitted."
                    )


def _extract_max_packet_bytes(config: Mapping[str, Any]) -> int:
    for container in (config, config.get("quota_policy"), config.get("limits"), config.get("policy")):
        if isinstance(container, Mapping):
            for key in ("max_packet_bytes", "packet_hard_cap_bytes"):
                val = container.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
    return DEFAULT_MAX_PACKET_BYTES


_ROLE_ALIAS_MAP: dict[str, str] = {
    "stage_1b_pdf_ocr": "stage1b_ocr",
    "stage_3b_micro_extract": "stage3b_micro_extract",
    "stage_4_ideator_a": "stage4_gemini",
    "stage_4_ideator_b": "stage4_kimi",
    "stage_5b_channel_c": "stage5b_channel_c",
    "stage_6b_cleanroom": "stage6b_cleanroom",
    "stage_6c_blind_critic": "stage6c_critic",
}


def _extract_roles_from_config(config: Mapping[str, Any]) -> dict[str, RoleBinding]:
    roles: dict[str, RoleBinding] = {
        k: _parse_role_binding(v) for k, v in DEFAULT_ROUTER_CONFIG["roles"].items()
    }

    adapters_cfg = config.get("adapters") if isinstance(config.get("adapters"), Mapping) else {}
    kimi_cli_effort = (
        adapters_cfg.get("kimi_code_cli", {}).get("thinking_effort")
        if isinstance(adapters_cfg.get("kimi_code_cli"), Mapping)
        else None
    )
    kimi_plat_effort = (
        adapters_cfg.get("kimi_platform_api", {}).get("reasoning_effort")
        if isinstance(adapters_cfg.get("kimi_platform_api"), Mapping)
        else None
    )

    # Format A: explicit `roles:` dictionary (supports both canonical and `config/models.yaml` role names).
    raw_roles = config.get("roles")
    if isinstance(raw_roles, Mapping):
        for role_name, spec in raw_roles.items():
            rname = str(role_name)
            if isinstance(spec, Mapping) and (spec.get("model_slug") or spec.get("model")):
                spec_copy = dict(spec)
                if "effort" not in spec_copy and "reasoning_effort" not in spec_copy:
                    adapter_norm = _normalize_adapter_key(str(spec_copy.get("adapter") or "agy_cli"))
                    if adapter_norm == "kimi_code_cli" and kimi_cli_effort:
                        spec_copy["effort"] = str(kimi_cli_effort)
                    elif adapter_norm == "kimi_platform_api" and kimi_plat_effort:
                        spec_copy["effort"] = str(kimi_plat_effort)
                binding = _parse_role_binding(spec_copy, default_stage=rname)
                roles[rname] = binding
                if rname in _ROLE_ALIAS_MAP:
                    roles[_ROLE_ALIAS_MAP[rname]] = binding
                if spec.get("batch_adapter") and spec.get("batch_model"):
                    batch_spec = {
                        "adapter": spec["batch_adapter"],
                        "model": spec["batch_model"],
                        "model_family": spec.get("model_family") or spec.get("family") or binding.family.value,
                        "profile": spec.get("profile") or AdapterProfile.PURE_TEXT_ZERO_TOOL.value,
                        "effort": kimi_plat_effort or "max",
                        "stage": binding.stage or "stage4",
                    }
                    batch_binding = _parse_role_binding(batch_spec, default_stage="stage4")
                    roles["stage4_kimi_batch"] = batch_binding
                    roles[f"{rname}_batch"] = batch_binding
            elif rname == "stage4_ideators" and isinstance(spec, list):
                for entry in spec:
                    if isinstance(entry, Mapping):
                        b = _parse_role_binding(entry, default_stage="stage4")
                        if b.family == ModelFamily.GEMINI:
                            roles["stage4_gemini"] = b
                        elif b.family == ModelFamily.KIMI:
                            if b.adapter == "kimi_platform_api":
                                roles["stage4_kimi_batch"] = b
                            else:
                                roles["stage4_kimi"] = b

    # Format B: `stages:` dictionary (e.g., stage4.ideators / stage6c.critic).
    raw_stages = config.get("stages")
    if isinstance(raw_stages, Mapping):
        s4 = raw_stages.get("stage4") or raw_stages.get("stage_4")
        if isinstance(s4, Mapping):
            ideators = s4.get("ideators")
            if isinstance(ideators, Mapping):
                for key, spec in ideators.items():
                    if isinstance(spec, Mapping):
                        b = _parse_role_binding(spec, default_stage="stage4")
                        if b.family == ModelFamily.GEMINI or "gemini" in str(key).lower():
                            roles["stage4_gemini"] = b
                        elif "batch" in str(key).lower() or b.adapter == "kimi_platform_api":
                            roles["stage4_kimi_batch"] = b
                        elif b.family == ModelFamily.KIMI or "kimi" in str(key).lower():
                            roles["stage4_kimi"] = b
            elif isinstance(ideators, list):
                for spec in ideators:
                    if isinstance(spec, Mapping):
                        b = _parse_role_binding(spec, default_stage="stage4")
                        if b.family == ModelFamily.GEMINI:
                            roles["stage4_gemini"] = b
                        elif b.adapter == "kimi_platform_api":
                            roles["stage4_kimi_batch"] = b
                        elif b.family == ModelFamily.KIMI:
                            roles["stage4_kimi"] = b
            for lane_key, target_role in (
                ("lane_a", "stage4_gemini"),
                ("gemini", "stage4_gemini"),
                ("lane_b", "stage4_kimi"),
                ("kimi", "stage4_kimi"),
                ("kimi_batch", "stage4_kimi_batch"),
            ):
                if isinstance(s4.get(lane_key), Mapping):
                    roles[target_role] = _parse_role_binding(s4[lane_key], default_stage="stage4")

        s6c = raw_stages.get("stage6c") or raw_stages.get("stage_6c")
        if isinstance(s6c, Mapping):
            spec = s6c.get("critic") if isinstance(s6c.get("critic"), Mapping) else s6c
            if isinstance(spec, Mapping) and (spec.get("model_slug") or spec.get("model")):
                roles["stage6c_critic"] = _parse_role_binding(spec, default_stage="stage6c")

        s6b = raw_stages.get("stage6b") or raw_stages.get("stage_6b")
        if isinstance(s6b, Mapping) and (s6b.get("model_slug") or s6b.get("model")):
            roles["stage6b_cleanroom"] = _parse_role_binding(s6b, default_stage="stage6b")

    # Format C: top-level `stage4_ideators` / `stage6c_critic` keys.
    if isinstance(config.get("stage4_ideators"), list):
        for spec in config["stage4_ideators"]:
            if isinstance(spec, Mapping):
                b = _parse_role_binding(spec, default_stage="stage4")
                if b.family == ModelFamily.GEMINI:
                    roles["stage4_gemini"] = b
                elif b.adapter == "kimi_platform_api":
                    roles["stage4_kimi_batch"] = b
                elif b.family == ModelFamily.KIMI:
                    roles["stage4_kimi"] = b
    if isinstance(config.get("stage6c_critic"), Mapping):
        roles["stage6c_critic"] = _parse_role_binding(config["stage6c_critic"], default_stage="stage6c")

    return roles


class ModelRouter:
    """3-family disjoint multi-LLM router enforcing `no_downgrade_pause`."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        adapters: Optional[Mapping[str, LLMAdapter]] = None,
        repo_root: Optional[Union[str, Path]] = None,
        credential_store: Optional[CredentialStore] = None,
    ) -> None:
        cfg = dict(config) if config is not None else dict(DEFAULT_ROUTER_CONFIG)
        self.on_quota_exhausted: str = _extract_quota_policy(cfg)
        if self.on_quota_exhausted != "no_downgrade_pause":
            raise ValueError(
                f"Invalid quota policy '{self.on_quota_exhausted}': "
                "Second Look strictly mandates on_quota_exhausted='no_downgrade_pause' "
                "(silent model downgrading is forbidden)."
            )
        _validate_role_quota_policies(cfg)

        self.max_packet_bytes: int = _extract_max_packet_bytes(cfg)
        self.roles: dict[str, RoleBinding] = _extract_roles_from_config(cfg)
        adapters_cfg = cfg.get("adapters") if isinstance(cfg.get("adapters"), Mapping) else {}
        self._kimi_cli_effort: str = str(
            (
                adapters_cfg.get("kimi_code_cli", {}).get("thinking_effort")
                if isinstance(adapters_cfg.get("kimi_code_cli"), Mapping)
                else None
            )
            or "high"
        )
        self._kimi_plat_effort: str = str(
            (
                adapters_cfg.get("kimi_platform_api", {}).get("reasoning_effort")
                if isinstance(adapters_cfg.get("kimi_platform_api"), Mapping)
                else None
            )
            or "max"
        )
        self.default_mode: str = str(cfg.get("default_mode") or "single_model").strip()
        raw_single_default = cfg.get("single_model_default")
        if isinstance(raw_single_default, Mapping) and (
            raw_single_default.get("model_slug") or raw_single_default.get("model")
        ):
            self.single_model_default: RoleBinding = _parse_role_binding(
                raw_single_default,
                default_stage="stage4",
            )
        else:
            self.single_model_default = _parse_role_binding(
                DEFAULT_ROUTER_CONFIG["single_model_default"],
                default_stage="stage4",
            )
        self.repo_root = Path(repo_root).resolve() if repo_root else Path.cwd().resolve()
        self.kimi_agent_file = Path(
            str(
                cfg.get("kimi_agent_file")
                or (
                    cfg.get("adapters", {}).get("kimi_code_cli", {}).get("agent_file")
                    if isinstance(cfg.get("adapters"), Mapping)
                    and isinstance(cfg.get("adapters", {}).get("kimi_code_cli"), Mapping)
                    else None
                )
                or "config/kimi_zero_tool_agent.md"
            )
        )
        if not self.kimi_agent_file.is_absolute():
            self.kimi_agent_file = (self.repo_root / self.kimi_agent_file).resolve()

        self._adapters_cfg: dict[str, dict[str, Any]] = {
            _normalize_adapter_key(str(k)): dict(v)
            for k, v in adapters_cfg.items()
            if isinstance(v, Mapping)
        }
        self._credential_store: Optional[CredentialStore] = credential_store
        self._adapters_lock = threading.Lock()
        self._adapters: dict[str, LLMAdapter] = {}
        if adapters:
            for key, adapter in adapters.items():
                self._adapters[_normalize_adapter_key(key)] = adapter

    @classmethod
    def from_yaml(
        cls,
        path: Union[str, Path],
        *,
        adapters: Optional[Mapping[str, LLMAdapter]] = None,
        repo_root: Optional[Union[str, Path]] = None,
        credential_store: Optional[CredentialStore] = None,
    ) -> "ModelRouter":
        yaml_path = Path(path).resolve()
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}")
        inferred_root = repo_root or (yaml_path.parent.parent if yaml_path.parent.name == "config" else yaml_path.parent)
        return cls(
            config=raw,
            adapters=adapters,
            repo_root=inferred_root,
            credential_store=credential_store,
        )

    def get_adapter(self, adapter_key: str) -> LLMAdapter:
        norm = _normalize_adapter_key(adapter_key)
        with self._adapters_lock:
            if norm in self._adapters:
                return self._adapters[norm]
            adapter_spec = self._adapters_cfg.get(norm, {})
            if norm == "agy_cli":
                agy_kwargs: dict[str, Any] = {}
                binary = adapter_spec.get("binary")
                if isinstance(binary, str) and binary.strip():
                    agy_kwargs["agy_bin"] = binary.strip()
                grace = adapter_spec.get("subprocess_timeout_grace_sec")
                if isinstance(grace, (int, float)) and not isinstance(grace, bool) and float(grace) >= 40.0:
                    agy_kwargs["timeout_pad_s"] = float(grace)
                adapter: LLMAdapter = AgyCliAdapter(**agy_kwargs)
            elif norm == "kimi_code_cli":
                kimi_kwargs: dict[str, Any] = {"agent_file": self.kimi_agent_file}
                binary = adapter_spec.get("binary")
                if isinstance(binary, str) and binary.strip():
                    kimi_kwargs["kimi_bin"] = binary.strip()
                effort = adapter_spec.get("thinking_effort")
                if isinstance(effort, str) and effort.strip():
                    kimi_kwargs["default_thinking_effort"] = effort.strip().lower()
                max_conc = adapter_spec.get("max_concurrency")
                if isinstance(max_conc, int) and not isinstance(max_conc, bool) and max_conc >= 1:
                    kimi_kwargs["max_concurrency"] = max_conc
                adapter = KimiCodeCliAdapter(**kimi_kwargs)
            elif norm == "kimi_platform_api":
                plat_kwargs: dict[str, Any] = {"credential_store": self._credential_store}
                base_url = adapter_spec.get("base_url")
                if isinstance(base_url, str) and base_url.strip():
                    plat_kwargs["base_url"] = base_url.strip()
                effort = adapter_spec.get("reasoning_effort")
                if isinstance(effort, str) and effort.strip():
                    plat_kwargs["default_reasoning_effort"] = effort.strip().lower()
                adapter = KimiPlatformApiAdapter(**plat_kwargs)
            elif norm == "openai_direct":
                oa_kwargs: dict[str, Any] = {"credential_store": self._credential_store}
                base_url = adapter_spec.get("base_url")
                if isinstance(base_url, str) and base_url.strip():
                    oa_kwargs["base_url"] = base_url.strip()
                adapter = OpenAiDirectAdapter(**oa_kwargs)
            elif norm == "anthropic_direct":
                an_kwargs: dict[str, Any] = {"credential_store": self._credential_store}
                base_url = adapter_spec.get("base_url")
                if isinstance(base_url, str) and base_url.strip():
                    an_kwargs["base_url"] = base_url.strip()
                anth_ver = adapter_spec.get("anthropic_version")
                if isinstance(anth_ver, str) and anth_ver.strip():
                    an_kwargs["anthropic_version"] = anth_ver.strip()
                adapter = AnthropicDirectAdapter(**an_kwargs)
            elif norm == "gemini_direct":
                gm_kwargs: dict[str, Any] = {"credential_store": self._credential_store}
                base_url = adapter_spec.get("base_url")
                if isinstance(base_url, str) and base_url.strip():
                    gm_kwargs["base_url"] = base_url.strip()
                adapter = GeminiDirectAdapter(**gm_kwargs)
            else:  # pragma: no cover
                raise FailClosedAdapterError(f"Unknown adapter '{adapter_key}'")
            self._adapters[norm] = adapter
            return adapter

    def _get_credential_store(self) -> CredentialStore:
        return self._credential_store if self._credential_store is not None else CredentialStore()

    def _is_cli_available(self, adapter_key: Literal["agy_cli", "kimi_code_cli"]) -> bool:
        if adapter_key in self._adapters:
            return True
        spec = self._adapters_cfg.get(adapter_key, {})
        default_bin = "agy" if adapter_key == "agy_cli" else "kimi"
        binary = str(spec.get("binary") or default_bin).strip() or default_bin
        return _is_cli_binary_installed(binary, adapter_key=adapter_key)

    def _has_direct_api_available(self, adapter_key: AdapterKey) -> bool:
        if adapter_key in self._adapters:
            return True
        store = self._get_credential_store()
        if adapter_key == "gemini_direct":
            return bool(store.get_key("GEMINI_API_KEY") or store.get_key("GOOGLE_API_KEY"))
        if adapter_key == "anthropic_direct":
            return bool(store.get_key("ANTHROPIC_API_KEY"))
        if adapter_key == "openai_direct":
            return bool(store.get_key("OPENAI_API_KEY"))
        if adapter_key == "kimi_platform_api":
            return bool(store.get_key("MOONSHOT_API_KEY"))
        return False

    def _default_direct_model_slug(self, adapter_key: AdapterKey) -> str:
        spec = self._adapters_cfg.get(adapter_key, {})
        configured = spec.get("default_model")
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        return _DEFAULT_DIRECT_MODELS.get(adapter_key, "gemini-4-neon")

    def resolve_single_model_binding(
        self,
        model_slug: Optional[str] = None,
        *,
        use_kimi_platform: bool = False,
        prefer_direct_api: bool = False,
    ) -> RoleBinding:
        """Resolve a single-model RoleBinding, inferring family & adapter with `no_downgrade_pause`.

        Routes to direct provider HTTP APIs (`openai_direct`, `anthropic_direct`, `gemini_direct`,
        `kimi_platform_api`) when ``prefer_direct_api=True``, when an OpenAI model slug is requested,
        or automatically when the required CLI binary (`agy` / `kimi`) is not installed and a
        matching direct provider API key is present.
        """
        slug = (model_slug or "").strip()
        if not slug:
            base = self.single_model_default
            if use_kimi_platform and base.family == ModelFamily.KIMI and base.adapter != "kimi_platform_api":
                tail = base.model_slug.split("/", 1)[1] if "/" in base.model_slug else base.model_slug
                plat_slug = tail if tail.lower().startswith("kimi-") else f"kimi-{tail}"
                return RoleBinding(
                    adapter="kimi_platform_api",
                    model_slug=plat_slug,
                    family=ModelFamily.KIMI,
                    effort=self._kimi_plat_effort,
                    profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
                    allow_python_exec=False,
                    stage=base.stage or "stage4",
                )

            preferred_direct = _FAMILY_DIRECT_ADAPTER.get(base.family, "gemini_direct")
            direct_candidates: list[AdapterKey] = [preferred_direct] + [
                cand
                for cand in ("gemini_direct", "anthropic_direct", "openai_direct", "kimi_platform_api")
                if cand != preferred_direct
            ]

            if prefer_direct_api:
                chosen_direct = next(
                    (cand for cand in direct_candidates if self._has_direct_api_available(cand)),
                    preferred_direct,
                )
                chosen_family = _DIRECT_ADAPTER_FAMILY[chosen_direct]
                chosen_slug = self._default_direct_model_slug(chosen_direct)
                return RoleBinding(
                    adapter=chosen_direct,
                    model_slug=chosen_slug,
                    family=chosen_family,
                    effort=(self._kimi_plat_effort if chosen_direct == "kimi_platform_api" else None),
                    profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
                    allow_python_exec=False,
                    stage=base.stage or "stage4",
                )

            if base.adapter in ("agy_cli", "kimi_code_cli") and not self._is_cli_available(base.adapter):
                available_direct = next(
                    (cand for cand in direct_candidates if self._has_direct_api_available(cand)),
                    None,
                )
                if available_direct is not None:
                    chosen_family = _DIRECT_ADAPTER_FAMILY[available_direct]
                    chosen_slug = self._default_direct_model_slug(available_direct)
                    return RoleBinding(
                        adapter=available_direct,
                        model_slug=chosen_slug,
                        family=chosen_family,
                        effort=(self._kimi_plat_effort if available_direct == "kimi_platform_api" else None),
                        profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
                        allow_python_exec=False,
                        stage=base.stage or "stage4",
                    )

            return base.model_copy(update={"stage": base.stage or "stage4"})

        family = _infer_family_from_slug(slug)
        if family == ModelFamily.OPENAI:
            adapter: AdapterKey = "openai_direct"
            effort: Optional[str] = None
            resolved_slug = slug
        elif family == ModelFamily.GEMINI:
            use_direct = prefer_direct_api or (
                not self._is_cli_available("agy_cli") and self._has_direct_api_available("gemini_direct")
            )
            adapter = "gemini_direct" if use_direct else "agy_cli"
            effort = None
            resolved_slug = slug
        elif family == ModelFamily.CLAUDE:
            use_direct = prefer_direct_api or (
                not self._is_cli_available("agy_cli") and self._has_direct_api_available("anthropic_direct")
            )
            adapter = "anthropic_direct" if use_direct else "agy_cli"
            effort = None
            resolved_slug = slug
        else:
            low = slug.lower()
            use_plat = (
                low.startswith("kimi-k3")
                or use_kimi_platform
                or prefer_direct_api
                or (
                    not self._is_cli_available("kimi_code_cli")
                    and self._has_direct_api_available("kimi_platform_api")
                )
            )
            if use_plat:
                adapter = "kimi_platform_api"
                effort = self._kimi_plat_effort
                if low.startswith("kimi-code/"):
                    tail = slug.split("/", 1)[1]
                    resolved_slug = tail if tail.lower().startswith("kimi-") else f"kimi-{tail}"
                else:
                    resolved_slug = slug
            else:
                adapter = "kimi_code_cli"
                effort = self._kimi_cli_effort
                resolved_slug = slug

        return RoleBinding(
            adapter=adapter,
            model_slug=resolved_slug,
            family=family,
            effort=effort,
            profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
            allow_python_exec=False,
            stage="stage4",
        )

    def select_blind_critic(
        self,
        proposing_families: Iterable[Union[ModelFamily, str]],
        *,
        requested_critic_family: Optional[Union[ModelFamily, str]] = None,
        allow_same_family: bool = False,
        single_model_binding: Optional[RoleBinding] = None,
    ) -> RoleBinding:
        """Select a blind critic binding.

        By default (`allow_same_family=False`), enforces strictly disjoint 3rd-family critique
        (`critic_family not in proposing_families`) and raises `ValueError` unconditionally on any
        self-grading attempt.

        When `allow_same_family=True`, returns a fresh-context (`allow_python_exec=False`,
        `stage='stage6c'`) `RoleBinding` for the single model without raising a self-grading error.
        """
        proposers = {_coerce_family(f) for f in proposing_families}
        if not proposers and not allow_same_family:
            raise ValueError("proposing_families must be non-empty when selecting a blind critic")

        if allow_same_family:
            base_binding: Optional[RoleBinding] = single_model_binding
            if base_binding is None and requested_critic_family is not None:
                requested = _coerce_family(requested_critic_family)
                if self.single_model_default.family == requested:
                    base_binding = self.single_model_default
                else:
                    for role_name in ("stage6c_critic", "stage4_gemini", "stage4_kimi", "stage4_kimi_batch"):
                        cand = self.roles.get(role_name)
                        if cand and cand.family == requested:
                            base_binding = cand
                            break
                if base_binding is None:
                    raise ValueError(
                        f"No configured adapter binding available for critic family '{requested.value}'"
                    )
            if base_binding is None:
                if len(proposers) == 1:
                    only_fam = next(iter(proposers))
                    if self.single_model_default.family == only_fam:
                        base_binding = self.single_model_default
                    else:
                        for role_name in ("stage4_gemini", "stage4_kimi", "stage6c_critic", "stage4_kimi_batch"):
                            cand = self.roles.get(role_name)
                            if cand and cand.family == only_fam:
                                base_binding = cand
                                break
                if base_binding is None:
                    base_binding = self.single_model_default

            return RoleBinding(
                adapter=base_binding.adapter,
                model_slug=base_binding.model_slug,
                family=base_binding.family,
                effort=base_binding.effort,
                profile=(
                    AdapterProfile.SCOPED_READ_ONLY_INSPECTION
                    if base_binding.adapter == "agy_cli"
                    else AdapterProfile.PURE_TEXT_ZERO_TOOL
                ),
                allow_python_exec=False,
                stage="stage6c",
            )

        default_critic = self.roles["stage6c_critic"]

        if requested_critic_family is not None:
            requested = _coerce_family(requested_critic_family)
            if requested in proposers:
                raise ValueError(
                    f"Self-grading violation: requested critic family '{requested.value}' is in "
                    f"proposing_families ({sorted(f.value for f in proposers)})."
                )
            if requested == default_critic.family:
                return default_critic
            # Look for a configured role matching the requested disjoint family (never falling back to a proposer).
            for role_name in ("stage6c_critic", "stage4_gemini", "stage4_kimi", "stage4_kimi_batch"):
                binding = self.roles.get(role_name)
                if binding and binding.family == requested:
                    return RoleBinding(
                        adapter=binding.adapter,
                        model_slug=binding.model_slug,
                        family=binding.family,
                        effort=binding.effort,
                        profile=(
                            AdapterProfile.SCOPED_READ_ONLY_INSPECTION
                            if binding.adapter == "agy_cli"
                            else AdapterProfile.PURE_TEXT_ZERO_TOOL
                        ),
                        allow_python_exec=False,
                        stage="stage6c",
                    )
            raise ValueError(f"No configured adapter binding available for critic family '{requested.value}'")

        if default_critic.family in proposers:
            raise ValueError(
                f"Self-grading violation: configured Stage 6C critic family '{default_critic.family.value}' "
                f"is in proposing_families ({sorted(f.value for f in proposers)}). "
                "A strictly disjoint 3rd model family is mandatory."
            )

        return default_critic

    def invoke_binding(
        self,
        binding: RoleBinding,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        json_schema: Optional[Union[dict[str, Any], str, Path]] = None,
        timeout_s: float = 300.0,
        conversation_id: Optional[str] = None,
        scoped_ro_files: Sequence[Union[str, Path]] = (),
        interactive_human_initiated: bool = True,
        enforce_packet_cap: bool = True,
    ) -> ModelResponse:
        """Invoke a `RoleBinding` while strictly enforcing `on_quota_exhausted='no_downgrade_pause'`."""
        adapter = self.get_adapter(binding.adapter)
        profile = binding.profile
        if profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION and not scoped_ro_files and binding.adapter == "agy_cli":
            # Pure-text call when no artifact slice is passed.
            profile = AdapterProfile.PURE_TEXT_ZERO_TOOL if not binding.allow_python_exec else profile

        effective_cap = (
            binding.packet_cap_bytes
            if binding.packet_cap_bytes is not None
            else self.max_packet_bytes
        )
        req = ModelRequest(
            prompt=prompt,
            model_slug=binding.model_slug,
            system_prompt=system_prompt,
            effort=binding.effort,
            profile=profile,
            json_schema=json_schema,
            timeout_s=timeout_s,
            conversation_id=conversation_id,
            scoped_ro_files=list(scoped_ro_files),
            allow_python_exec=binding.allow_python_exec,
            stage=binding.stage,
            interactive_human_initiated=interactive_human_initiated,
            enforce_packet_cap_bytes=effective_cap if enforce_packet_cap else None,
        )
        try:
            return adapter.invoke(req)
        except QuotaPauseError:
            # Explicit no_downgrade_pause invariant: NEVER catch to downgrade or swap models.
            raise

    def invoke_role(
        self,
        role_name: str,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        json_schema: Optional[Union[dict[str, Any], str, Path]] = None,
        timeout_s: float = 300.0,
        conversation_id: Optional[str] = None,
        scoped_ro_files: Sequence[Union[str, Path]] = (),
        interactive_human_initiated: bool = True,
        enforce_packet_cap: bool = True,
    ) -> ModelResponse:
        if role_name not in self.roles:
            raise ValueError(f"Unknown router role '{role_name}' (configured: {sorted(self.roles)})")
        return self.invoke_binding(
            self.roles[role_name],
            prompt,
            system_prompt=system_prompt,
            json_schema=json_schema,
            timeout_s=timeout_s,
            conversation_id=conversation_id,
            scoped_ro_files=scoped_ro_files,
            interactive_human_initiated=interactive_human_initiated,
            enforce_packet_cap=enforce_packet_cap,
        )

    def run_stage4_ideation(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        json_schema: Optional[Union[dict[str, Any], str, Path]] = None,
        timeout_s: float = 300.0,
        use_kimi_platform: bool = False,
        interactive_human_initiated: bool = True,
    ) -> Stage4IdeationResult:
        """Dispatch Stage 4 parallel divergent ideators (Gemini + Kimi) with zero cross-visibility.

        Propagates `QuotaPauseError` immediately without downgrading or switching models.
        """
        gemini_binding = self.roles["stage4_gemini"]
        kimi_role = "stage4_kimi_batch" if use_kimi_platform else "stage4_kimi"
        kimi_binding = self.roles[kimi_role]

        if gemini_binding.family == kimi_binding.family:
            raise ValueError("Stage 4 parallel ideators must belong to two distinct model families")

        def _call(binding: RoleBinding) -> tuple[ModelFamily, ModelResponse]:
            resp = self.invoke_binding(
                binding,
                prompt,
                system_prompt=system_prompt,
                json_schema=json_schema,
                timeout_s=timeout_s,
                conversation_id=None,
                interactive_human_initiated=interactive_human_initiated,
                enforce_packet_cap=True,
            )
            return binding.family, resp

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_gemini = pool.submit(_call, gemini_binding)
            fut_kimi = pool.submit(_call, kimi_binding)
            fam_g, resp_g = fut_gemini.result()
            fam_k, resp_k = fut_kimi.result()

        responses = {fam_g: resp_g, fam_k: resp_k}
        return Stage4IdeationResult(
            responses=responses,
            proposing_families=(fam_g, fam_k),
        )

    def run_stage4_single_model(
        self,
        prompt: str,
        *,
        model_slug: Optional[str] = None,
        binding: Optional[RoleBinding] = None,
        system_prompt: Optional[str] = None,
        json_schema: Optional[Union[dict[str, Any], str, Path]] = None,
        timeout_s: float = 300.0,
        use_kimi_platform: bool = False,
        prefer_direct_api: bool = False,
        interactive_human_initiated: bool = True,
        scoped_ro_files: Sequence[Union[str, Path]] = (),
        enforce_packet_cap: bool = True,
    ) -> Stage4IdeationResult:
        """Dispatch Stage 4 ideation using ONLY one resolved model binding (`no_downgrade_pause`)."""
        resolved = binding or self.resolve_single_model_binding(
            model_slug,
            use_kimi_platform=use_kimi_platform,
            prefer_direct_api=prefer_direct_api,
        )
        safe_binding = resolved.model_copy(update={"stage": resolved.stage or "stage4"})
        resp = self.invoke_binding(
            safe_binding,
            prompt,
            system_prompt=system_prompt,
            json_schema=json_schema,
            timeout_s=timeout_s,
            conversation_id=None,
            scoped_ro_files=scoped_ro_files,
            interactive_human_initiated=interactive_human_initiated,
            enforce_packet_cap=enforce_packet_cap,
        )
        return Stage4IdeationResult(
            responses={safe_binding.family: resp},
            proposing_families=(safe_binding.family,),
        )

    def run_stage6c_blind_critic(
        self,
        prompt: str,
        *,
        proposing_families: Iterable[Union[ModelFamily, str]],
        scoped_ro_files: Sequence[Union[str, Path]] = (),
        system_prompt: Optional[str] = None,
        json_schema: Optional[Union[dict[str, Any], str, Path]] = None,
        timeout_s: float = 300.0,
        requested_critic_family: Optional[Union[ModelFamily, str]] = None,
        allow_same_family: bool = False,
        single_model_binding: Optional[RoleBinding] = None,
    ) -> ModelResponse:
        """Run Stage 6C fresh-context blind hostile critic.

        By default (`allow_same_family=False`), enforces a strictly disjoint 3rd family and raises
        `ValueError` if critic family overlaps `proposing_families`. When `allow_same_family=True`,
        runs a fresh-context (`conversation_id=None`, `allow_python_exec=False`, `stage='stage6c'`)
        review using the single model. Always propagates `QuotaPauseError` (`no_downgrade_pause`).
        """
        critic_binding = self.select_blind_critic(
            proposing_families,
            requested_critic_family=requested_critic_family,
            allow_same_family=allow_same_family,
            single_model_binding=single_model_binding,
        )
        # Always fresh context (conversation_id=None) and zero python execution on Stage 6C.
        configured_cap = (
            critic_binding.packet_cap_bytes
            if critic_binding.packet_cap_bytes is not None
            else self.max_packet_bytes
        )
        critic_updates: dict[str, Any] = {
            "allow_python_exec": False,
            "stage": "stage6c",
            "profile": (
                AdapterProfile.SCOPED_READ_ONLY_INSPECTION
                if scoped_ro_files and critic_binding.adapter == "agy_cli"
                else AdapterProfile.PURE_TEXT_ZERO_TOOL
            ),
        }
        if critic_binding.adapter != "agy_cli":
            # Text-only Stage 6C critics receive bounded inlined deliverables instead of scoped RO tools.
            critic_updates["packet_cap_bytes"] = max(configured_cap, 120_000)
        safe_binding = critic_binding.model_copy(update=critic_updates)
        return self.invoke_binding(
            safe_binding,
            prompt,
            system_prompt=system_prompt,
            json_schema=json_schema,
            timeout_s=timeout_s,
            conversation_id=None,
            scoped_ro_files=scoped_ro_files if safe_binding.adapter == "agy_cli" else (),
            interactive_human_initiated=True,
            enforce_packet_cap=True,
        )
