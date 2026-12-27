"""Simplified user profile learning system with EMA-based tracking."""

import json
import os
import re
import textwrap
from datetime import datetime
from typing import Any, Dict, List

from mnemoai.client.ui import turn_view
from mnemoai.utils.atomic_write import atomic_write_json
from mnemoai.utils.config import config
from mnemoai.utils.file_lock import file_lock
from mnemoai.utils.logger import logger
from mnemoai.utils.paths import profile_dir

# A pre-fix profile (no ``_recount_repaired`` flag) counted once per MESSAGE rather
# than once per turn, so it is inflated at any real size. Above this the count is
# certainly wrong and is reset; below it, a profile is young enough that keeping the
# value costs nothing (and it may be a genuine handful of turns).
_INFLATION_SUSPECT_THRESHOLD = 50

# How close to a bound (or to the 0.5 default) counts as "saturated" — i.e. the
# EMA was folded so many times that the value no longer carries signal.
_SATURATION_EPSILON = 0.01


def _is_user_prompt(message: Dict) -> bool:
    """True when ``message`` is something the user actually typed.

    A tool RESULT encodes to ``role: "user"`` (see ``message_codec``), and the
    client also prepends injected context (steering, the episodic block) to real
    prompts — none of which is an "interaction". ``turn_view.user_prompt_text``
    is the single shared definition of what the user said; it returns "" for
    every synthetic case.
    """
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    content = message.get("content")
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                text = block
                break
            if isinstance(block, dict) and block.get("text"):
                text = str(block["text"])
                break
    return bool(turn_view.user_prompt_text(text))


class UserProfileManager:
    """Manages user interaction patterns with efficient EMA-based learning."""

    # Intent patterns for classification
    INTENT_PATTERNS = {
        "debug": r"\b(error|bug|issue|problem|not working|broken|fail|debug|fix)\b",
        "learn": r"\b(how|what|why|explain|understand|learn|teach|documentation)\b",
        "implement": r"\b(create|build|implement|make|write|develop|code|add)\b",
        "optimize": r"\b(improve|optimize|faster|better|performance|refactor|efficient)\b",
        "review": r"\b(review|check|look at|analyze|examine|audit)\b",
        "configure": r"\b(setup|configure|install|deploy|set up|initialize)\b",
        "search": r"\b(find|search|locate|where|look for)\b",
        "read": r"\b(read|show|display|get|fetch|retrieve)\b",
    }

    # Domain keywords for detection
    DOMAIN_KEYWORDS = {
        "python": ["python", "pip", "pytest", "django", "flask", "pandas", "numpy"],
        "javascript": ["javascript", "node", "npm", "react", "vue", "typescript"],
        "devops": ["docker", "kubernetes", "ci/cd", "jenkins", "terraform", "ansible"],
        "aws": ["aws", "ec2", "s3", "lambda", "sagemaker", "bedrock", "cloudformation"],
        "databases": ["sql", "postgres", "mysql", "mongodb", "redis", "database"],
    }

    # Technical terms for level detection
    TECHNICAL_TERMS = [
        "api",
        "async",
        "callback",
        "closure",
        "decorator",
        "dependency",
        "endpoint",
        "framework",
        "middleware",
        "microservice",
        "oauth",
        "polymorphism",
        "refactor",
        "repository",
        "scalability",
        "schema",
        "singleton",
        "threading",
        "validation",
        "webpack",
        "websocket",
    ]

    def __init__(
        self, profile_path: str | None = None, *, model_scope: str | None = None
    ) -> None:
        """Initialize user profile manager.

        Args:
            profile_path: Optional path to profile file
        """
        if profile_path is None:
            profile_name = config.get("PROFILE", {}).get("NAME", "default")
            profile_path = os.path.join(str(profile_dir()), f"{profile_name}.json")

        self.profile_path = profile_path
        self.model_scope = model_scope
        with file_lock(self.profile_path + ".lock"):
            self._initialize_profile()
            self._profile_stamp = self._disk_stamp()

    def _initialize_profile(self):
        self.profile = self._load_profile()

        # Migrate legacy profile if needed
        if not self.profile.get("_legacy_migrated", False):
            self._migrate_profile()

        # Repair a profile inflated by the pre-fix double counting (one-shot).
        if not self.profile.get("_recount_repaired", False):
            self._repair_inflated_counts()

        # Repair a technical_level driven to the floor by the missing neutral
        # case (one-shot, separate flag — the count repair ran before that fix).
        if not self.profile.get("_tech_signal_repaired", False):
            self._repair_degenerate_tech_level()

        # Drop tool outcomes recorded when a failure could not be (one-shot).
        if not self.profile.get("_outcomes_repaired", False):
            self._repair_unlabeled_outcomes()

    def _load_profile(self) -> Dict:
        """Load existing profile or create new one.

        Returns:
            Profile dictionary
        """
        if os.path.exists(self.profile_path):
            try:
                with open(self.profile_path, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load profile: {e}")

        # New simplified profile structure
        return {
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "interaction_count": 0,
            # EMA-based metrics (0-1 scale)
            "verbosity": 0.5,  # 0=concise, 1=detailed
            "directness": 0.5,  # 0=conversational, 1=direct
            "technical_level": 0.5,  # 0=beginner, 1=expert
            "abstraction": 0.5,  # 0=examples, 1=concepts
            # Domain tracking
            "top_domains": [],  # [{name, score, last_seen}]
            # Tool success patterns
            "tool_patterns": {},  # intent -> tool -> {success, total}
            # Migration flag
            "_legacy_migrated": True,
        }

    def _migrate_profile(self) -> None:
        """Migrate legacy profile to new simplified schema."""
        logger.info("Migrating legacy profile to new schema...")

        # Initialize new fields if missing
        for field, default in [
            ("verbosity", 0.5),
            ("directness", 0.5),
            ("technical_level", 0.5),
            ("abstraction", 0.5),
            ("top_domains", []),
            ("tool_patterns", {}),
        ]:
            if field not in self.profile:
                self.profile[field] = default

        # Migrate from legacy complexity_preference
        complexity = self.profile.get("complexity_preference", {})
        simple = complexity.get("simple", 0)
        detailed = complexity.get("detailed", 0)
        if simple + detailed > 0:
            self.profile["verbosity"] = detailed / (simple + detailed)

        # Migrate from legacy sentiment
        sentiment = self.profile.get("sentiment", {})
        direct = sentiment.get("direct", 0)
        polite = sentiment.get("polite", 0) + sentiment.get("exploratory", 0)
        if direct + polite > 0:
            self.profile["directness"] = direct / (direct + polite)

        # Migrate from legacy communication_patterns
        comm = self.profile.get("communication_patterns", {})
        tech_depth = comm.get("technical_depth", 0)
        if tech_depth > 0:
            # Normalize: 0-5 = beginner, 5-10 = intermediate, 10+ = expert
            self.profile["technical_level"] = min(1.0, tech_depth / 15)

        # Migrate from legacy abstraction_level
        abstraction = self.profile.get("abstraction_level", {})
        concrete = abstraction.get("concrete", 0)
        abstract = abstraction.get("abstract", 0)
        if concrete + abstract > 0:
            self.profile["abstraction"] = abstract / (concrete + abstract)

        # Migrate from legacy domain_expertise
        domains = self.profile.get("domain_expertise", {})
        if domains:
            sorted_domains = sorted(domains.items(), key=lambda x: x[1], reverse=True)[
                :3
            ]
            max_score = max(d[1] for d in sorted_domains) if sorted_domains else 1
            self.profile["top_domains"] = [
                {
                    "name": name,
                    "score": score / max_score,  # Normalize to 0-1
                    "last_seen": datetime.now().isoformat(),
                }
                for name, score in sorted_domains
            ]

        self.profile["_legacy_migrated"] = True
        self._save_profile()
        logger.info("Profile migration complete")

    def _repair_inflated_counts(self) -> None:
        """Undo the damage from re-analyzing the whole history every turn (one-shot).

        Profiling used to receive all of ``agent.messages`` after each turn, so
        turn N re-counted every earlier prompt: ``interaction_count`` grew as
        N²/2 (an observed profile reached 62,977) and each trait's EMA was folded
        the same messages thousands of times, pulling it to a degenerate value —
        one real profile showed ``technical_level`` at 0.0002 and ``abstraction``
        pinned at exactly 0.5.

        **The true count is not recoverable, so it is not guessed.** Inverting N²/2
        looks appealing but assumes the old per-turn increment was 1, when it was
        actually 1 + (tool results that turn) — the overshoot is √(1+k), i.e. 2-3×
        for a tool-heavy user (100 turns at 8 tools/turn estimated 301). A number
        that wrong is worse than none, because its only real consumer is the "enough
        data to profile you" gate. So the count RESETS to 0 and re-accrues honestly
        at one per turn; the cost is re-earning that gate, which takes five turns.

        Traits are only reset when they're **saturated** (at a bound, or sitting on
        the neutral default): an unsaturated value still carries real signal.
        Every pre-fix profile is inflated, not just the extreme ones — 50 real turns
        already read as 1,275 — and the absence of ``_recount_repaired`` identifies a
        pre-fix profile exactly. Runs once, flagged in the profile.
        """
        count = self.profile.get("interaction_count", 0)
        try:
            count = int(count)
        except (TypeError, ValueError):
            count = 0

        if count > _INFLATION_SUSPECT_THRESHOLD:
            logger.info(
                f"Resetting inflated profile count ({count} → 0): it was "
                "incremented once per message, not once per turn"
            )
            self.profile["interaction_count"] = 0
            for trait in ("verbosity", "directness", "technical_level", "abstraction"):
                value = self.profile.get(trait)
                if not isinstance(value, (int, float)):
                    continue
                # Saturated = washed out by repeated folding; reset to neutral so
                # it can re-learn. A mid-range value is kept.
                if value <= _SATURATION_EPSILON or value >= 1 - _SATURATION_EPSILON:
                    self.profile[trait] = 0.5

        self.profile["_recount_repaired"] = True
        self._save_profile()

    def _repair_degenerate_tech_level(self) -> None:
        """Reset a ``technical_level`` sitting at the floor (one-shot).

        Every turn whose prompt held none of the 21 listed terms used to fold a 0.0
        observation, so the EMA converged to zero for any user — and the summary
        then tells the model "beginner-level" on every turn. ``analyze_conversation``
        no longer folds without evidence, but an EMA already at the floor needs many
        technical turns to climb out of the "beginner" bucket, so it is reset to the
        neutral prior and re-learns from real evidence only.

        Only a **saturated** value is touched, the same rule (and epsilon) as
        :meth:`_repair_inflated_counts`: an unsaturated one still carries signal.
        """
        value = self.profile.get("technical_level")
        if isinstance(value, (int, float)) and value <= _SATURATION_EPSILON:
            logger.info(
                f"Resetting degenerate profile technical_level ({value:.5f} → 0.5): "
                "a prompt without listed technical terms was counted as evidence "
                "of a beginner"
            )
            self.profile["technical_level"] = 0.5

        self.profile["_tech_signal_repaired"] = True
        self._save_profile()

    def _repair_unlabeled_outcomes(self) -> None:
        """Drop tool patterns recorded when only successes could be (one-shot).

        ``record_tool_outcome`` was only ever called with a hardcoded ``True``,
        from the success path, so every sample was a success: one real profile
        held 39,375 samples at a 100.00% rate with not one recorded failure. A
        counter whose denominator equals its numerator carries no information —
        it ranks tools by *frequency* while labelling the result a success rate.

        **A pre-fix profile and a young profile that has genuinely only succeeded
        are indistinguishable**, so the rule is simply "no failure anywhere →
        start over". The cost for the young one is a handful of samples; the cost
        of keeping them is a ``Tools:`` hint nothing can tell apart from the
        poisoned kind. Runs once, flagged in the profile.
        """
        patterns = self.profile.get("tool_patterns") or {}
        samples = 0
        labelled = False
        for tools in patterns.values():
            if not isinstance(tools, dict):
                continue
            for stats in tools.values():
                if not isinstance(stats, dict):
                    continue
                total = stats.get("total", 0) or 0
                samples += total
                if total > (stats.get("success", 0) or 0):
                    labelled = True

        if samples and not labelled:
            logger.info(
                f"Clearing {samples} unlabelled tool-outcome samples: every one "
                "was recorded as a success, so the success rate was 100% by "
                "construction. Outcomes now record failures too."
            )
            self.profile["tool_patterns"] = {}

        self.profile["_outcomes_repaired"] = True
        self._save_profile()

    def _disk_stamp(self) -> tuple[int, int] | None:
        try:
            stat = os.stat(self.profile_path)
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns

    def _tool_patterns(self) -> dict:
        if getattr(self, "model_scope", None) is None:
            return self.profile.setdefault("tool_patterns", {})
        return self.profile.setdefault("model_tool_patterns", {}).setdefault(
            self.model_scope, {}
        )

    def _save_profile(self) -> None:
        """Save profile to disk."""
        os.makedirs(os.path.dirname(self.profile_path), exist_ok=True)
        self.profile["last_updated"] = datetime.now().isoformat()

        # Prune tool_patterns to prevent unbounded growth
        MAX_TOOLS_PER_INTENT = 10
        for intent, tools in self._tool_patterns().items():
            if len(tools) > MAX_TOOLS_PER_INTENT:
                # Keep top tools by success rate
                sorted_tools = sorted(
                    tools.items(),
                    key=lambda x: x[1]["success"] / max(x[1]["total"], 1),
                    reverse=True,
                )[:MAX_TOOLS_PER_INTENT]
                self._tool_patterns()[intent] = dict(sorted_tools)

        try:
            atomic_write_json(self.profile_path, self.profile)
            self._profile_stamp = self._disk_stamp()
        except Exception as e:
            logger.error(f"Failed to save profile: {e}")

    def _update_ema(
        self, current: float, observation: float, alpha: float = 0.15
    ) -> float:
        """Update value using exponential moving average.

        Args:
            current: Current EMA value (0-1)
            observation: New observation (0 or 1)
            alpha: Smoothing factor (higher = more weight to recent)

        Returns:
            Updated EMA value
        """
        return alpha * observation + (1 - alpha) * current

    def classify_intent(self, query: str) -> str:
        """Classify query intent for tool pattern tracking.

        Args:
            query: User query text

        Returns:
            Intent classification string
        """
        query_lower = query.lower()

        # Check patterns in priority order
        for intent, pattern in self.INTENT_PATTERNS.items():
            if re.search(pattern, query_lower):
                return intent

        return "general"

    def record_tool_outcome(
        self,
        intent: str,
        tools_used: List[Dict[str, Any]],
        success: bool,
    ) -> None:
        """Update tool success patterns from task outcomes.

        One sample per (intent, tool) per turn, so the ratio reads "of the turns
        that used this tool for this intent, this fraction ended in success" —
        turn-level attribution, not per-call: a turn that used eight tools and
        ended badly counts against all eight.

        ``success`` is deliberately **required**. It used to default to True and
        the one call site passed the literal, so every sample was a success and
        the ratio could only ever be 1.00 — a frequency count wearing a success
        label (see :meth:`_repair_unlabeled_outcomes`).

        Args:
            intent: Classified intent (debug, implement, etc.)
            tools_used: List of tools from extract_tools_from_messages()
            success: Whether the turn that used these tools succeeded
        """
        if not tools_used:
            return

        with file_lock(self.profile_path + ".lock"):
            self.profile = self._load_profile()
            counts = self._tool_patterns().setdefault(intent, {})
            for tool in tools_used:
                tool_name = tool.get("name", "unknown")
                if tool_name == "unknown":
                    continue
                stats = counts.setdefault(tool_name, {"success": 0, "total": 0})
                stats["total"] += 1
                if success:
                    stats["success"] += 1
            self._save_profile()

    def analyze_conversation(self, messages: List[Dict]) -> None:
        """Analyze conversation and update profile with EMA.

        Args:
            messages: List of conversation messages
        """
        if not messages:
            return

        # Only messages the USER actually typed. A ToolMessage encodes to
        # ``role: "user"`` (message_codec), so filtering on the role alone counted
        # every tool RESULT as an interaction: one turn with 3 tool calls scored 4,
        # which both inflated `interaction_count` and tripped the "enough data"
        # gate in get_profile_summary after a single tool-heavy turn.
        user_messages = [msg for msg in messages if _is_user_prompt(msg)]
        if not user_messages:
            return

        with file_lock(self.profile_path + ".lock"):
            self.profile = self._load_profile()
            # Update interaction count. `.get` with a default, not `+=` on a bare key:
            # a legacy profile predating this field would otherwise raise KeyError
            # inside `client.query`'s try block, replacing an answer the user had
            # ALREADY seen streamed with "Something went wrong".
            try:
                current = int(self.profile.get("interaction_count") or 0)
            except (TypeError, ValueError):
                current = 0
            self.profile["interaction_count"] = current + len(user_messages)

            # Analyze each user message
            for msg in user_messages:
                content = self._extract_text_content(msg)
                if content:
                    self._analyze_message(content)

            self._save_profile()

    def _extract_text_content(self, message: Dict) -> str:
        """The text the USER typed in ``message`` ("" if none).

        Injected context is stripped, because every trait here is scored from this
        string and the raw message is mostly not the user's words. With a 5-entry
        episodic block prepended, "fix it" (6 chars) measured 496 — so a terse user
        was profiled as verbose, and `technical_level`/`abstraction` were
        keyword-scored over a paragraph of tool names. The signal was not merely
        noisy, it was INVERTED, and it fired on every turn episodic memory injected.
        """
        content = message.get("content", [])
        if isinstance(content, str):
            raw = content
        elif isinstance(content, list):
            raw = " ".join(
                item.get("text", "") for item in content if isinstance(item, dict)
            )
        else:
            return ""
        return turn_view.user_prompt_text(raw)

    def _analyze_message(self, content: str) -> None:
        """Analyze message and update EMA metrics.

        Args:
            content: Message content text
        """
        content_lower = content.lower()

        # === VERBOSITY ===
        # Short messages (< 50 chars) = concise, long (> 200) = detailed
        if len(content) < 50:
            verbosity_signal = 0.0
        elif len(content) > 200:
            verbosity_signal = 1.0
        else:
            verbosity_signal = (len(content) - 50) / 150  # Linear interpolation

        # Explicit markers
        concise_markers = ["brief", "short", "quick", "just", "simply", "only"]
        detailed_markers = [
            "detailed",
            "comprehensive",
            "thorough",
            "explain fully",
            "in depth",
        ]

        if any(m in content_lower for m in concise_markers):
            verbosity_signal = 0.0
        elif any(m in content_lower for m in detailed_markers):
            verbosity_signal = 1.0

        self.profile["verbosity"] = self._update_ema(
            self.profile.get("verbosity", 0.5), verbosity_signal
        )

        # === DIRECTNESS ===
        # Imperatives = direct, questions/politeness = conversational
        directness_signal = 0.5

        imperative_starters = [
            "show",
            "give",
            "create",
            "make",
            "write",
            "fix",
            "add",
            "remove",
            "delete",
        ]
        polite_markers = [
            "please",
            "could you",
            "would you",
            "can you",
            "thanks",
            "thank you",
        ]
        question_markers = ["?", "how do", "what is", "why does", "can i"]

        has_imperative = any(
            content_lower.startswith(imp) for imp in imperative_starters
        )
        has_polite = any(m in content_lower for m in polite_markers)
        has_question = any(m in content_lower for m in question_markers)

        if has_imperative and not has_polite:
            directness_signal = 1.0
        elif has_polite or has_question:
            directness_signal = 0.2

        self.profile["directness"] = self._update_ema(
            self.profile.get("directness", 0.5), directness_signal
        )

        # === TECHNICAL LEVEL ===
        # A prompt with none of the listed terms is NO evidence, not evidence of a
        # beginner: the list is 21 words, so most real prompts match nothing and
        # folding a 0.0 observation on each of those turns drags the EMA to the
        # floor whoever is typing (observed: 0.0002 after 915 interactions — and it
        # got there AGAIN after _repair_inflated_counts had reset it, because that
        # repair fixed the inflation, not this signal). The three sibling traits
        # each default their signal to 0.5 when no marker matches; this one had no
        # neutral case, so it skips the fold entirely instead.
        tech_count = sum(1 for term in self.TECHNICAL_TERMS if term in content_lower)
        if tech_count:
            tech_signal = min(1.0, tech_count / 3)  # 3+ technical terms = expert
            self.profile["technical_level"] = self._update_ema(
                self.profile.get("technical_level", 0.5), tech_signal
            )

        # === ABSTRACTION ===
        concrete_markers = [
            "example",
            "show me",
            "sample",
            "demo",
            "code for",
            "how to",
        ]
        abstract_markers = [
            "explain",
            "why",
            "concept",
            "theory",
            "principle",
            "understand",
        ]

        wants_concrete = any(m in content_lower for m in concrete_markers)
        wants_abstract = any(m in content_lower for m in abstract_markers)

        if wants_concrete and not wants_abstract:
            abstraction_signal = 0.0
        elif wants_abstract and not wants_concrete:
            abstraction_signal = 1.0
        else:
            abstraction_signal = 0.5

        self.profile["abstraction"] = self._update_ema(
            self.profile.get("abstraction", 0.5), abstraction_signal
        )

        # === DOMAINS ===
        detected_domains = {}
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw in content_lower)
            if matches > 0:
                detected_domains[domain] = matches

        if detected_domains:
            self._update_domains(detected_domains)

    def _update_domains(self, detected: Dict[str, int]) -> None:
        """Update top domains with decay.

        Args:
            detected: Dict of domain -> match count
        """
        current_domains = {d["name"]: d for d in self.profile.get("top_domains", [])}

        # Decay existing scores
        for domain in current_domains.values():
            domain["score"] = domain["score"] * 0.95  # 5% decay per interaction

        # Add/update detected domains
        for name, count in detected.items():
            boost = min(0.3, count * 0.1)  # Up to 0.3 boost per detection
            if name in current_domains:
                current_domains[name]["score"] = min(
                    1.0, current_domains[name]["score"] + boost
                )
                current_domains[name]["last_seen"] = datetime.now().isoformat()
            else:
                current_domains[name] = {
                    "name": name,
                    "score": boost,
                    "last_seen": datetime.now().isoformat(),
                }

        # Keep top 5 domains
        sorted_domains = sorted(
            current_domains.values(),
            key=lambda x: x["score"],
            reverse=True,
        )[:5]

        # Filter out very low scores
        self.profile["top_domains"] = [d for d in sorted_domains if d["score"] > 0.05]

    def get_profile_summary(self) -> str:
        """Generate compact profile summary for system prompt.

        Returns:
            Formatted profile summary (~100 tokens)
        """
        # Preserve this manager's view unless another terminal published an update.
        if self._disk_stamp() != self._profile_stamp:
            with file_lock(self.profile_path + ".lock"):
                self.profile = self._load_profile()
                self._profile_stamp = self._disk_stamp()
        if self.profile.get("interaction_count", 0) < 5:
            return ""  # Not enough data

        # Determine style labels from EMA values
        verbosity = self.profile.get("verbosity", 0.5)
        directness = self.profile.get("directness", 0.5)
        tech_level = self.profile.get("technical_level", 0.5)
        abstraction = self.profile.get("abstraction", 0.5)

        verbosity_label = (
            "concise"
            if verbosity < 0.4
            else "detailed" if verbosity > 0.6 else "balanced"
        )
        style_label = (
            "direct"
            if directness > 0.6
            else "conversational" if directness < 0.4 else "balanced"
        )
        tech_label = (
            "expert"
            if tech_level > 0.7
            else "intermediate" if tech_level > 0.4 else "beginner"
        )
        abstraction_label = (
            "examples"
            if abstraction < 0.4
            else "concepts" if abstraction > 0.6 else "mixed"
        )

        # Top domains
        top_domains = self.profile.get("top_domains", [])[:3]
        domains_str = (
            ", ".join(d["name"] for d in top_domains) if top_domains else "general"
        )

        # Best tools per intent (top 3 intents with best tools)
        tool_hints = []
        tool_patterns = self._tool_patterns()

        # Sort intents by total usage
        sorted_intents = sorted(
            tool_patterns.items(),
            key=lambda x: sum(t["total"] for t in x[1].values()),
            reverse=True,
        )[:3]

        for intent, tools in sorted_intents:
            if not tools:
                continue
            # A ranking needs something to rank BY: with no failure recorded for
            # this intent every rate is 1.00, so `max` returns whichever tool the
            # dict happened to yield first — a hint chosen by nothing. Say nothing
            # until the outcomes discriminate.
            if not any(s.get("total", 0) > s.get("success", 0) for s in tools.values()):
                continue
            # Get best tool by success rate (min 3 uses)
            qualified_tools = [
                (name, stats) for name, stats in tools.items() if stats["total"] >= 3
            ]
            if qualified_tools:
                best_tool = max(
                    qualified_tools, key=lambda x: x[1]["success"] / x[1]["total"]
                )
                tool_hints.append(f"{intent}: {best_tool[0]}")

        tools_str = "; ".join(tool_hints) if tool_hints else "learning"

        return textwrap.dedent(f"""
                <profile>
                Style: {verbosity_label}, {style_label}, {tech_label}-level
                Domains: {domains_str}
                Prefers: {abstraction_label}
                Tools: {tools_str}
                </profile>
            """).strip()
