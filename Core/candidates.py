"""
Dragoon — core/candidates.py (Phase 2)

Exports:
  generate_and_score(text) -> dict   matching TRD Section 3.2:
    {
      "candidates": [{"text": str, "embedding_score": float,
                       "keyword_score": float, "combined_score": float}, ...],
      "selected_index": int | None,
      "action": "auto_execute" | "disambiguate"
    }

Called only for command-type input (after core.intent classifies it).
Never raises. On total failure (no candidates producible at all), forces
"disambiguate" rather than guessing — silent wrong-execution is the one
outcome Phase 2's exit criteria explicitly forbids, so failure must never
look like confidence.
"""

import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone

import ollama

from Core.hardening import should_block_command

MODEL_NAME = "qwen3.5:2b"
EMBED_MODEL_NAME = "qwen3-embedding:0.6b"
MAX_MODEL_RETRIES = 3
MODEL_RETRY_DELAY_SECONDS = 0.5

logger = logging.getLogger("dragoon")

# --- Config (TRD Section 4 — single source of truth, keep values here only) ---
N_CANDIDATES = 3
TEMPERATURE = 0.1
MODEL_SEED = 42
AUTO_EXECUTE_THRESHOLD = 0.75
AGREEMENT_THRESHOLD = 0.80  # [needs empirical tuning] starting value, not yet validated at scale
EMBED_WEIGHT = 0.6
KEYWORD_WEIGHT = 0.4

LOW_CONFIDENCE_LOG = "logs/low_confidence_candidates.jsonl"

# Known command vocabulary — must stay in sync with the Phase 4 tool registry.
# Canonical phrasing for each supported action; candidates are scored against
# these, not against each other.
# Known command vocabulary — must stay in sync with the Phase 4 tool registry.
# Multiple natural phrasings per action, not one terse canonical phrase —
# a single anchor like "set a reminder" scores poorly against a full
# paraphrased sentence even when the meaning clearly matches.
KNOWN_COMMANDS = [
    "set a reminder", "remind me to do something", "schedule a reminder for later",
    "delete a reminder", "remove a reminder", "cancel a reminder",
    "open a file", "open a document", "open my notes", "launch a file",
    "calculate a math expression", "do a calculation", "compute a math problem",
    "get the current time", "what time is it", "tell me the time",
    "add an item to a list", "add something to my shopping list", "put an item on my list",
    "send a message", "text someone", "message a contact",
    "start a timer", "set a timer for some minutes", "begin a countdown",
    "check the weather", "what's the weather like", "get the weather forecast",
]

# Additional paraphrases added to improve matching for edge cases (spreadsheets,
# percentage calculations, square roots, spreadsheets/excel files, explicit
# phrasing variations). Keep in sync with Phase 4 tool registry.
KNOWN_COMMANDS += [
    "add numbers", "add two numbers", "sum two numbers", "add one number to another",
    "open spreadsheet", "open excel file", "open the spreadsheet", "open the budget spreadsheet",
    "calculate percentage", "what's the percentage of", "what's the percent of",
    "what's X% of Y", "what is X percent of Y", "what's 18% of 250",
    "calculate square root", "square root of", "sqrt of",
    "multiply numbers", "multiply two numbers", "calculate product",
    "calculate X plus Y", "calculate X minus Y", "calculate X times Y",
    "calculate X divided by Y",
    "text a contact that a message", "message a contact that a message",
]

VAGUE_REFERENCE_RE = re.compile(
    r"\b(?:it|this|that|those|these|thing|things|again|usual|stuff|something|"
    r"anything|the same|my last|"
    r"the last|previous)\b",
    re.IGNORECASE,
)


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _retry_delay(attempt: int) -> float:
    return MODEL_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))


def _normalize_api_response(payload):
    """Accept both dict-like and object-like Ollama responses."""
    if isinstance(payload, dict):
        return payload
    if hasattr(payload, "model_dump"):
        try:
            model_dump = payload.model_dump()
            if isinstance(model_dump, dict):
                return model_dump
        except Exception:
            pass
    if hasattr(payload, "dict"):
        try:
            payload_dict = payload.dict()
            if isinstance(payload_dict, dict):
                return payload_dict
        except Exception:
            pass
    return getattr(payload, "__dict__", {})


def _embed_batch(texts):
    """Batch-embed a list of strings in a single call. Returns a list of
    float vectors, same length/order as `texts`; None per item on failure."""
    if not texts:
        return []

    # Disabled Ollama means no trustworthy embedding is available, so callers
    # must disambiguate rather than score with a synthetic substitute.
    if os.environ.get("DRAGOON_DISABLE_OLLAMA", "0") == "1":
        logger.warning("_embed_batch: Ollama disabled; refusing synthetic embeddings")
        return [None] * len(texts)

    for attempt in range(1, MAX_MODEL_RETRIES + 1):
        try:
            response = ollama.embed(model=EMBED_MODEL_NAME, input=texts)
            payload = _normalize_api_response(response)
            embeddings = payload.get("embeddings")
            if embeddings is None:
                embeddings = getattr(response, "embeddings", None)
            if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                raise ValueError("embedding payload length mismatch")
            vectors = []
            for embedding in embeddings:
                if not isinstance(embedding, (list, tuple)) or not embedding:
                    raise ValueError("embedding vector must be a non-empty list")
                vector = [float(value) for value in embedding]
                if not all(math.isfinite(value) for value in vector):
                    raise ValueError("embedding vector contains a non-finite value")
                vectors.append(vector)
            return vectors
        except Exception as exc:
            if attempt == MAX_MODEL_RETRIES:
                logger.exception("_embed_batch: embedding call failed after retries for %s texts", len(texts))
                return [None] * len(texts)
            time.sleep(_retry_delay(attempt))


def _cosine_similarity(a, b):
    if a is None or b is None:
        return 0.0
    if len(a) != len(b) or not a:
        return 0.0
    norm_a = math.sqrt(math.fsum(value * value for value in a))
    norm_b = math.sqrt(math.fsum(value * value for value in b))
    denom = norm_a * norm_b
    if denom == 0:
        return 0.0
    return math.fsum(left * right for left, right in zip(a, b)) / denom


def _keyword_overlap(candidate_text, known_command):
    c_words = set(candidate_text.lower().split())
    k_words = set(known_command.lower().split())
    if not k_words:
        return 0.0
    return len(c_words & k_words) / len(k_words)


def _fallback_candidates_for_text(text):
    """Deterministic local fallback used when Ollama is unavailable or broken.
    It preserves the intended safety behavior by returning canonical command
    paraphrases ranked by keyword overlap rather than raw user text."""
    scored = sorted(KNOWN_COMMANDS, key=lambda k: _keyword_overlap(text, k), reverse=True)
    if not scored:
        return [text]
    top_score = _keyword_overlap(text, scored[0]) if scored else 0.0
    if top_score >= 0.5:
        return [scored[0]] * N_CANDIDATES
    return [k for k in scored[:N_CANDIDATES]] or [text]


def _generate_candidates(text):
    """Generate low-variance interpretations using fixed, distinct seeds."""
    candidates = []
    prompt = (
        "Rephrase this user command as a SHORT canonical action phrase — 3-6 words, "
        "not a full sentence. Match the style of: \"set a reminder\", \"open a file\", "
        "\"start a timer\". No preamble, no punctuation beyond the phrase itself.\n"
        f"Command: \"{text}\""
    )
    for sample_index in range(N_CANDIDATES):
        # If Ollama is explicitly disabled (tests / offline), use a simple
        # deterministic fallback by selecting the closest known command
        # phrasings by keyword overlap to produce stable candidates.
        if os.environ.get("DRAGOON_DISABLE_OLLAMA", "0") == "1":
            # rank known commands by keyword overlap
            scored = sorted(KNOWN_COMMANDS, key=lambda k: _keyword_overlap(text, k), reverse=True)
            top_score = _keyword_overlap(text, scored[0]) if scored else 0.0
            # If the input is close to a known command, simulate high model
            # agreement by repeating the user's complete command. Preserving
            # the original text keeps arguments such as names, times, and
            # expressions available to the agent loop.
            if top_score >= 0.5:
                candidates = [text.strip()] * N_CANDIDATES
            else:
                for k in scored[:N_CANDIDATES]:
                    candidates.append(k)
            break
        for attempt in range(1, MAX_MODEL_RETRIES + 1):
            try:
                # Distinct fixed seeds preserve a bounded self-consistency
                # check without returning to high-temperature sampling.
                response = ollama.chat(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    think=False,
                    options={
                        "temperature": TEMPERATURE,
                        "seed": MODEL_SEED + sample_index,
                    },
                )
                payload = _normalize_api_response(response)
                message = payload.get("message", {})
                if not isinstance(message, dict):
                    message = _normalize_api_response(message)
                candidate_text = message.get("content")
                if candidate_text is None:
                    candidate_text = getattr(response, "message", None)
                    if candidate_text is not None:
                        candidate_text = getattr(candidate_text, "content", None)
                if not isinstance(candidate_text, str):
                    raise ValueError("model returned non-string content")
                normalized = candidate_text.strip()
                if normalized:
                    candidates.append(normalized)
                    break
                raise ValueError("model returned empty content")
            except Exception as exc:
                if attempt == MAX_MODEL_RETRIES:
                    logger.exception("_generate_candidates: model call failed for text=%r", text)
                    break
                time.sleep(_retry_delay(attempt))

    return candidates if len(candidates) == N_CANDIDATES else []


def _pairwise_agreement(vectors):
    """Average pairwise cosine similarity among the candidates' own embeddings —
    NOT against known commands. High = model converged on the same interpretation
    across samples (self-consistency, i.e. it was actually confident). Low = the
    N samples disagree with each other, which is real evidence of ambiguity even
    when one sample individually scores well against the known vocabulary."""
    valid = [v for v in vectors if v is not None]
    if len(valid) < 2:
        return 0.0
    sims = [
        _cosine_similarity(valid[i], valid[j])
        for i in range(len(valid)) for j in range(i + 1, len(valid))
    ]
    return sum(sims) / len(sims) if sims else 1.0


def _log_low_confidence(text, result):
    try:
        os.makedirs("logs", exist_ok=True)
        with open(LOW_CONFIDENCE_LOG, "a") as f:
            f.write(json.dumps({"timestamp": _now_iso(), "raw_text": text, "result": result}) + "\n")
    except Exception as e:
        logger.error(f"_log_low_confidence: failed to write log: {e}")


def _is_clear_math_command(text: str) -> bool:
    """Recognize arithmetic with explicit operands before paraphrase scoring."""
    if re.search(r"\b(?:square root|sqrt)\s+of\s+\d+(?:\.\d+)?", text, re.IGNORECASE):
        return True
    number_count = len(re.findall(r"\d+(?:\.\d+)?", text))
    math_cue = re.search(
        r"\b(calculate|compute|add|sum|plus|subtract|minus|multiply|times|divide|over)\b|[+\-*/%]",
        text.lower(),
    )
    return number_count >= 2 and math_cue is not None


def _is_incomplete_math_command(text: str) -> bool:
    """Recognize a math cue that has only one numeric operand."""
    if re.search(r"\b(?:square root|sqrt)\b", text, re.IGNORECASE):
        return False
    number_count = len(re.findall(r"\d+(?:\.\d+)?", text))
    math_cue = re.search(
        r"\b(calculate|compute|add|sum|plus|subtract|minus|multiply|times|divide|over)\b",
        text.lower(),
    )
    return number_count == 1 and math_cue is not None


def _missing_side_effect_slot(text: str) -> str | None:
    """Return a clarification when a side-effect request lacks concrete slots."""
    value = text.strip()
    lower = value.lower()
    message_match = re.search(
        r"\b(?:send\s+(?:a\s+)?message\s+to\s+(?P<sent_recipient>.+?)|"
        r"(?:text|message)\s+(?P<recipient>.+?))"
        r"\s+that\s+(?P<content>.+)$",
        value,
        re.IGNORECASE,
    )
    vague_text = (
        message_match.group("recipient") or message_match.group("sent_recipient")
        if message_match else value
    )
    if VAGUE_REFERENCE_RE.search(vague_text):
        return "What specifically are you referring to?"

    if re.search(r"\bremind me\b|\b(?:set|create|schedule)\s+(?:a\s+)?reminder\b", lower):
        has_time = bool(re.search(
            r"\b(?:at|by|in|for)\s+(?:\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?|"
            r"\d+\s+(?:seconds?|minutes?|hours?|days?)\b)|"
            r"\b(?:today|tonight|tomorrow|next\s+(?:week|month|monday|tuesday|"
            r"wednesday|thursday|friday|saturday|sunday))\b",
            lower,
        ))
        if not has_time:
            return "When should I set the reminder?"

        task_match = re.search(
            r"\bremind me to\s+(.+)$|\b(?:set|create)\s+(?:a\s+)?reminder\s+to\s+(.+)$",
            value,
            re.IGNORECASE,
        )
        task = next((part for part in task_match.groups() if part), "") if task_match else ""
        if not task:
            return "What should I remind you about?"
        task = re.split(
            r"\b(?:at|by|in|for)\s+(?:\d|one\b|two\b|three\b|four\b|five\b)|"
            r"\b(?:today|tonight|tomorrow|next\s+)",
            task,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" .,!?")
        if not task or task.lower() in {"something", "me"}:
            return "What should I remind you about?"

    if re.search(r"\b(?:text|message|send\s+(?:a\s+)?message)\b", lower):
        if message_match:
            recipient = (
                message_match.group("recipient")
                or message_match.group("sent_recipient")
            ).strip()
            content = message_match.group("content").strip()
            if not recipient:
                return "Who should I send the message to?"
            if not content:
                return "What should the message say?"
        else:
            recipient_match = re.search(r"\bto\s+(.+)$", value, re.IGNORECASE)
            if not recipient_match:
                return "Who should I send the message to?"
            return f"What should I say to {recipient_match.group(1).strip()}?"

    if re.search(r"\b(?:start|set)\s+(?:a\s+)?timer\b|\bcountdown\b", lower):
        if not re.search(
            r"\b\d+\s*(?:seconds?|minutes?|hours?)\b|"
            r"\b(?:one|two|three|four|five|ten|fifteen|twenty|thirty)\s+"
            r"(?:seconds?|minutes?|hours?)\b",
            lower,
        ):
            return "How long should the timer be?"

    if re.search(r"\b(?:delete|remove|open|read)\b", lower):
        if re.search(r"\b(?:delete|remove)\b", lower):
            target_match = re.search(r"\b(?:delete|remove)\s+(.+)$", value, re.IGNORECASE)
            if not target_match or not target_match.group(1).strip(" .!?"):
                return "What exactly should I delete or remove?"
            if target_match.group(1).strip(" .!?").lower() in {
                "a reminder", "the reminder", "my reminder", "a file", "the file",
                "the item", "an item",
            }:
                return "Which specific item should I delete or remove?"
        if re.search(r"\b(?:open|read)\b", lower):
            file_match = re.search(
                r"\b(?:open|read)\s+(?:(?:the|my|a|an)\s+)?(?:file|document|spreadsheet)\b"
                r"(?:\s+(?:called|named))?\s*(.*)$",
                value,
                re.IGNORECASE,
            )
            if file_match and not file_match.group(1).strip(" .!?"):
                return "Which file should I open?"

            if re.fullmatch(r"\s*(?:open|read)\s+(?:a|an|the)?\s*(?:file|document|spreadsheet)\s*[.!?]*", value, re.IGNORECASE):
                return "Which file should I open?"

    list_match = re.search(
        r"\b(?:add|put)\s+(.+?)\s+(?:to|on)\s+(?:(?:my|the)\s+)?(?:[\w']+\s+)?list\b",
        value,
        re.IGNORECASE,
    )
    if re.search(r"\b(?:add|put)\b.*\blist\b", lower) and (
        not list_match or not list_match.group(1).strip(" .!?")
    ):
        return "What item should I add to the list?"

    return None


def generate_and_score(text: str) -> dict:
    """
    Generate N candidate interpretations of a command, score each against
    the known command vocabulary, and decide whether to auto-execute the
    best one or ask the user to disambiguate.
    """
    # Simple heuristic: inputs containing vague pronouns/words ("thing", "it",
    # "that", "again", "usual") are treated as ambiguous and forced to
    # disambiguate to avoid silent wrong-executions. This is a defensive rule
    # for Phase 2 where ambiguous inputs must never be auto-executed.
    if not isinstance(text, str) or not text.strip():
        logger.warning("generate_and_score: empty or invalid input received")
        return {"candidates": [], "selected_index": None, "action": "disambiguate"}

    lower = text.lower()
    blocked, reason = should_block_command(text)
    if blocked:
        logger.warning("generate_and_score: blocked unsafe input %r (%s)", text, reason)
        return {"candidates": [], "selected_index": None, "action": "disambiguate"}
    slot_clarification = _missing_side_effect_slot(text)
    if slot_clarification:
        result = {
            "candidates": [{"text": text.strip(), "embedding_score": 0.0, "keyword_score": 0.0, "combined_score": 0.0}],
            "selected_index": None,
            "action": "disambiguate",
            "agreement_score": 0.0,
            "clarification": slot_clarification,
        }
        _log_low_confidence(text, result)
        return result
    if _is_incomplete_math_command(text):
        operand = re.search(r"\d+(?:\.\d+)?", text).group(0)
        result = {
            "candidates": [
                {
                    "text": text.strip(),
                    "embedding_score": 0.0,
                    "keyword_score": 0.0,
                    "combined_score": 0.0,
                }
            ],
            "selected_index": None,
            "action": "disambiguate",
            "agreement_score": 1.0,
            "clarification": f"What operation should I perform on {operand}?",
        }
        _log_low_confidence(text, result)
        return result
    raw_candidates = _generate_candidates(text)

    if not raw_candidates:
        logger.error(f"generate_and_score: no candidates produced for text={text!r}")
        result = {"candidates": [], "selected_index": None, "action": "disambiguate"}
        _log_low_confidence(text, result)
        return result
    if len(raw_candidates) != N_CANDIDATES:
        logger.error(
            "generate_and_score: expected %s candidates, got %s for text=%r",
            N_CANDIDATES,
            len(raw_candidates),
            text,
        )
        result = {"candidates": [], "selected_index": None, "action": "disambiguate"}
        _log_low_confidence(text, result)
        return result

    # One batch call for all candidates, one batch call for the vocabulary —
    # not N+M separate calls. Matters once Phase 8 profiling starts.
    candidate_vectors = _embed_batch(raw_candidates)
    scoring_candidates = raw_candidates
    known_vectors = _embed_batch(KNOWN_COMMANDS)

    if any(vector is None for vector in candidate_vectors + known_vectors):
        result = {
            "candidates": [
                {
                    "text": candidate,
                    "embedding_score": 0.0,
                    "keyword_score": 0.0,
                    "combined_score": 0.0,
                }
                for candidate in raw_candidates
            ],
            "selected_index": None,
            "action": "disambiguate",
            "agreement_score": 0.0,
        }
        logger.warning("generate_and_score: embedding unavailable; forcing disambiguation for %r", text)
        _log_low_confidence(text, result)
        return result

    scored = []
    for c_text, score_text, c_vec in zip(raw_candidates, scoring_candidates, candidate_vectors):
        embed_score = max(
            (_cosine_similarity(c_vec, kv) for kv in known_vectors), default=0.0
        )
        keyword_score = max(
            (_keyword_overlap(score_text, kc) for kc in KNOWN_COMMANDS), default=0.0
        )
        combined = EMBED_WEIGHT * embed_score + KEYWORD_WEIGHT * keyword_score
        scored.append({
            "text": c_text,
            "embedding_score": round(embed_score, 4),
            "keyword_score": round(keyword_score, 4),
            "combined_score": round(combined, 4),
        })

    best_index = max(range(len(scored)), key=lambda i: scored[i]["combined_score"])
    best_score = scored[best_index]["combined_score"]
    agreement = _pairwise_agreement(candidate_vectors)
    if _is_clear_math_command(text):
        # Never let a sampled paraphrase replace explicit operands. A model can
        # rewrite digits as words or otherwise alter the calculation.
        scored[best_index]["text"] = text.strip()

    # Both conditions required: the best candidate must match known vocabulary
    # AND the N samples must have converged on it, not just one lucky guess
    # scoring well while the others disagreed.
    action = "auto_execute" if (
        best_score >= AUTO_EXECUTE_THRESHOLD
        and agreement >= AGREEMENT_THRESHOLD
    ) else "disambiguate"
    if action == "auto_execute":
        # Execute the user's original phrasing so names, times, paths, and
        # message content are not lost when the model emits a short paraphrase.
        scored[best_index]["text"] = text.strip()
    result = {
        "candidates": scored,
        "selected_index": best_index,
        "action": action,
        "agreement_score": round(agreement, 4),
    }

    if action == "disambiguate":
        _log_low_confidence(text, result)

    return result
