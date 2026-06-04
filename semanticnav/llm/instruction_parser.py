"""Instruction parser using LangChain LCEL and GPT-4o for SemanticNav."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from semanticnav.llm.prompts import INSTRUCTION_PARSING_PROMPT


# ---------------------------------------------------------------------------
# Pydantic output model (used by PydanticOutputParser)
# ---------------------------------------------------------------------------


class NavigationPlan(BaseModel):
    """Structured navigation plan parsed from a natural language instruction."""

    landmarks: List[str] = Field(
        default_factory=list,
        description="Named locations or objects mentioned in the instruction.",
    )
    actions: List[str] = Field(
        default_factory=list,
        description="Action verbs extracted from the instruction (walk, turn, stop, etc.).",
    )
    waypoints: List[str] = Field(
        default_factory=list,
        description="Ordered list of location descriptions to visit.",
    )
    spatial_relations: List[str] = Field(
        default_factory=list,
        description="Spatial phrases describing positional relationships.",
    )


# ---------------------------------------------------------------------------
# Output dataclass returned to callers
# ---------------------------------------------------------------------------


@dataclass
class ParsedInstruction:
    """Result of parsing a navigation instruction.

    Attributes:
        instruction: The original instruction string.
        landmarks: List of named locations or objects.
        actions: List of extracted action verbs.
        waypoints: Ordered list of waypoint description strings.
        spatial_relations: Spatial relationship phrases.
        raw_response: Raw LLM response string (for debugging).
    """

    instruction: str
    landmarks: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    waypoints: List[str] = field(default_factory=list)
    spatial_relations: List[str] = field(default_factory=list)
    raw_response: str = ""


# ---------------------------------------------------------------------------
# InstructionParser
# ---------------------------------------------------------------------------


class InstructionParser:
    """Parses free-form navigation instructions into structured waypoint sequences.

    Uses a LangChain LCEL chain: ``prompt | llm | output_parser``.
    Responses are optionally cached to ``config['cache_path']`` to avoid
    redundant API calls.

    Args:
        config: LLM configuration dict. Expected keys:
            - ``model`` (str): OpenAI model name, default ``"gpt-4o"``.
            - ``temperature`` (float): Sampling temperature.
            - ``max_tokens`` (int): Max tokens in response.
            - ``api_timeout`` (int): Request timeout in seconds.
            - ``retry_attempts`` (int): Retry count on failure.
            - ``cache_responses`` (bool): Whether to cache responses.
            - ``cache_path`` (str): Path to JSON cache file.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.cache_responses: bool = bool(config.get("cache_responses", True))
        self.cache_path: str = str(config.get("cache_path", ".cache/llm_responses.json"))
        self._cache: Dict[str, Any] = self._load_cache()
        self._chain = self._build_chain()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(
        self,
        instruction: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> ParsedInstruction:
        """Parse a navigation instruction into structured data.

        Args:
            instruction: Free-form navigation instruction.
            context: Optional context dict with key ``"current_location"`` (str).

        Returns:
            ParsedInstruction with landmarks, actions, waypoints, and relations.
        """
        context = context or {}
        context_str = context.get("current_location", "unknown location")

        cache_key = self._make_cache_key(instruction, context_str)
        if self.cache_responses and cache_key in self._cache:
            cached = self._cache[cache_key]
            return ParsedInstruction(
                instruction=instruction,
                landmarks=cached.get("landmarks", []),
                actions=cached.get("actions", []),
                waypoints=cached.get("waypoints", []),
                spatial_relations=cached.get("spatial_relations", []),
                raw_response=cached.get("raw_response", ""),
            )

        # Run the LCEL chain
        try:
            result: NavigationPlan = self._chain.invoke(
                {"instruction": instruction, "context": context_str}
            )
            parsed = ParsedInstruction(
                instruction=instruction,
                landmarks=result.landmarks,
                actions=result.actions,
                waypoints=result.waypoints,
                spatial_relations=result.spatial_relations,
                raw_response="",  # PydanticOutputParser produces the model directly
            )
        except Exception as exc:
            # Graceful fallback: treat entire instruction as one waypoint
            parsed = ParsedInstruction(
                instruction=instruction,
                landmarks=[],
                actions=["walk"],
                waypoints=[instruction],
                spatial_relations=[],
                raw_response=str(exc),
            )

        # Cache the result
        if self.cache_responses:
            self._cache[cache_key] = {
                "landmarks": parsed.landmarks,
                "actions": parsed.actions,
                "waypoints": parsed.waypoints,
                "spatial_relations": parsed.spatial_relations,
                "raw_response": parsed.raw_response,
            }
            self._save_cache()

        return parsed

    # ------------------------------------------------------------------
    # Chain construction
    # ------------------------------------------------------------------

    def _build_chain(self):
        """Build the LangChain LCEL chain: prompt | llm | output_parser.

        Returns:
            A Runnable chain that accepts a dict and returns NavigationPlan.
        """
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=self.config.get("model", "gpt-4o"),
            temperature=float(self.config.get("temperature", 0.0)),
            max_tokens=int(self.config.get("max_tokens", 1024)),
            timeout=int(self.config.get("api_timeout", 30)),
            max_retries=int(self.config.get("retry_attempts", 3)),
        )

        output_parser = PydanticOutputParser(pydantic_object=NavigationPlan)

        # LCEL chain with fallback JSON extraction
        chain = INSTRUCTION_PARSING_PROMPT | llm | output_parser
        return chain

    # ------------------------------------------------------------------
    # Output parsing helpers
    # ------------------------------------------------------------------

    def _parse_output(self, response: str) -> NavigationPlan:
        """Extract structured data from a raw LLM response string.

        Handles cases where the response contains a JSON object embedded in text.

        Args:
            response: Raw string from the LLM.

        Returns:
            NavigationPlan with extracted fields.
        """
        # Find JSON block
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            json_str = response[start:end]
            try:
                data = json.loads(json_str)
                return NavigationPlan(
                    landmarks=data.get("landmarks", []),
                    actions=data.get("actions", []),
                    waypoints=data.get("waypoints", []),
                    spatial_relations=data.get("spatial_relations", []),
                )
            except json.JSONDecodeError:
                pass

        # Fallback: create minimal plan from instruction text
        return NavigationPlan(
            landmarks=[],
            actions=["walk"],
            waypoints=[response.strip()],
            spatial_relations=[],
        )

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def _make_cache_key(self, instruction: str, context: str) -> str:
        """Create a deterministic cache key from instruction and context.

        Args:
            instruction: Navigation instruction string.
            context: Context string.

        Returns:
            MD5 hex digest string used as cache key.
        """
        content = f"{instruction}||{context}"
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    def _load_cache(self) -> Dict[str, Any]:
        """Load the response cache from disk.

        Returns:
            Dictionary of cached responses.
        """
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save_cache(self) -> None:
        """Persist the current cache to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        try:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, indent=2, ensure_ascii=False)
        except OSError:
            pass  # non-fatal: cache is best-effort
