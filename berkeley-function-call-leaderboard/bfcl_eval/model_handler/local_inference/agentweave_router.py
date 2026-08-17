from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Any


def _tool_name(tool: dict[str, Any]) -> str:
    fn = tool.get("function", tool)
    return str(fn.get("name", "tool"))


def _tool_text(tool: dict[str, Any]) -> str:
    fn = tool.get("function", tool)
    return " ".join(
        str(value)
        for value in (fn.get("name", ""), fn.get("description", ""))
        if value
    )


def _provider_group(name: str) -> str:
    clean = name.replace(".", "_")
    bits = [bit for bit in clean.split("_") if bit]
    if len(bits) <= 1:
        return clean
    if clean.startswith("GorillaFileSystem_"):
        return "GorillaFileSystem"
    if bits[0].lower().endswith("api"):
        return bits[0]
    return bits[0]


def _latest_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content", "")
            if isinstance(content, str):
                return content
            return json.dumps(content, sort_keys=True)
    return json.dumps(messages[-1] if messages else {}, sort_keys=True)


@dataclass(frozen=True)
class _Provider:
    name: str
    relevance: float


class BFCLToolRouter:
    """AgentWeave routing adapter for the standard BFCL candidate-function list.

    BFCL questions, ground truth, and function definitions are not modified. The
    adapter only chooses the function subset exposed to the downstream model.

    The small exact team search mirrors AgentWeave's GlobalTeamOptimizer objective
    for this BFCL adapter while remaining self-contained inside bfcl_eval. This
    avoids a dependency on the unrelated package currently occupying the
    ``agentweave`` name on PyPI.
    """

    def __init__(
        self,
        max_provider_agents: int = 4,
        max_tools: int = 6,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if max_provider_agents < 1:
            raise ValueError("max_provider_agents must be >= 1")
        if max_tools < 1:
            raise ValueError("max_tools must be >= 1")
        self.max_provider_agents = max_provider_agents
        self.max_tools = max_tools
        self.embedding_model = embedding_model
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.embedding_model)
        return self._model

    def _similarities(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        vectors = self.model.encode([query] + texts, normalize_embeddings=True)
        return [float(vectors[0] @ vector) for vector in vectors[1:]]

    @staticmethod
    def _team_score(team: tuple[_Provider, ...], required: set[str]) -> float:
        if not team:
            return 0.0
        covered = {provider.name for provider in team} & required
        coverage = len(covered) / max(1, len(required))
        trust = 0.8
        diversity = min(1.0, 1.0 / max(1, len(team)))
        redundancy = 0.0
        latency_score = 1 / (1 + 1 / 1000)
        cost_score = 1.0
        communication_score = 1 / (1 + max(0, len(team) - 1) * 0.15)
        return (
            0.42 * coverage
            + 0.18 * trust
            + 0.10 * diversity
            + 0.10 * (1 - redundancy)
            + 0.08 * latency_score
            + 0.07 * cost_score
            + 0.05 * communication_score
        )

    def _select_provider_team(
        self, provider_names: list[str], provider_scores: list[float]
    ) -> list[str]:
        scored = sorted(
            (_Provider(name, score) for name, score in zip(provider_names, provider_scores)),
            key=lambda item: (-item.relevance, item.name),
        )
        required = {
            item.name
            for item in scored[: min(self.max_provider_agents, len(scored))]
        }
        eligible = [item for item in scored if item.name in required and item.relevance > -1.0]
        if not eligible:
            return [scored[0].name] if scored else []

        best: tuple[_Provider, ...] | None = None
        best_score = float("-inf")
        for size in range(1, min(self.max_provider_agents, len(eligible)) + 1):
            for team in itertools.combinations(eligible, size):
                score = self._team_score(team, required)
                tie_key = tuple(provider.name for provider in team)
                best_key = tuple(provider.name for provider in best) if best else ()
                if score > best_score or (score == best_score and tie_key < best_key):
                    best = team
                    best_score = score
        return [provider.name for provider in (best or ())]

    def select(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if len(functions) <= self.max_tools:
            return list(functions)

        query = _latest_user_text(messages)
        groups: dict[str, list[dict[str, Any]]] = {}
        for function in functions:
            groups.setdefault(_provider_group(_tool_name(function)), []).append(function)

        provider_names = sorted(groups)
        provider_scores = self._similarities(
            query,
            [" ".join(_tool_text(tool) for tool in groups[name]) for name in provider_names],
        )
        chosen_providers = self._select_provider_team(provider_names, provider_scores)

        selected: list[dict[str, Any]] = []
        for provider in chosen_providers:
            selected.extend(groups[provider])

        if len(selected) > self.max_tools:
            scores = self._similarities(query, [_tool_text(tool) for tool in selected])
            order = sorted(
                range(len(selected)),
                key=lambda idx: (-scores[idx], _tool_name(selected[idx])),
            )
            selected = [selected[idx] for idx in order[: self.max_tools]]

        return selected or [functions[0]]


__all__ = ["BFCLToolRouter"]
