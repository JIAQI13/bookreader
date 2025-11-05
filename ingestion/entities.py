"""
General, lightweight entity extractor for books:
- Extracts capitalized spans (1-4 tokens) as candidate entities.
- Filters common stopwords and noise.
- Infers type (Character/Place/Entity) using local context heuristics.
"""
import re
from typing import List, Dict

_CAP_SPAN = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b")

CAP_STOPWORDS = {
    # Common capitalized words/tokens to ignore
    "The", "And", "A", "An", "Of", "In", "On", "At", "For", "To", "From", "With",
    "Chapter", "Page", "Contents", "Preface", "Prologue", "Epilogue", "Appendix",
    # Months, days (often capitalized)
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
}

PLACE_HINT_TOKENS = {
    # Tokens that often appear in place names
    "City", "River", "Mount", "Mountain", "Forest", "Valley", "Tower", "Gate",
    "Bay", "Lake", "Island", "Plain", "Road", "Street", "Bridge", "Hill",
    "Fortress", "Harbor", "Harbour", "Gulf", "Sea", "Ocean", "Village", "Town",
    "Realm", "Kingdom", "Province",
}

CHAR_HINT_TOKENS = {
    # Titles and words associated with people
    "Lord", "Lady", "King", "Queen", "Prince", "Princess", "Captain", "Master",
    "Sir", "Madam", "Mr", "Mrs", "Ms", "Doctor", "Professor",
}

SPEECH_VERBS = {"said", "asked", "replied", "whispered", "cried", "shouted", "told", "answered"}
PRONOUNS = {"he", "she", "him", "her", "his", "hers"}

class EntityExtractor:
    def __init__(self, max_per_chunk: int = 8):
        self.max_per_chunk = max_per_chunk

    def _normalize_space(self, text: str) -> str:
        return " ".join((text or "").split())

    def _window_context(self, text: str, name: str, radius: int = 64) -> str:
        """
        Returns a small window around the first occurrence of name.
        """
        try:
            idx = text.find(name)
            if idx == -1:
                return ""
            start = max(0, idx - radius)
            end = min(len(text), idx + len(name) + radius)
            return text[start:end]
        except Exception:
            return ""

    def _is_noise(self, cand: str) -> bool:
        # Ignore very short tokens and stopwords
        if len(cand) < 2:
            return True
        words = cand.split()
        if any(w in CAP_STOPWORDS for w in words):
            return True
        # Avoid over-long or unlikely patterns
        if len(words) > 4:
            return True
        # Heuristic: ignore all-caps or containing digits
        if re.search(r"[A-Z]{2,}", cand) and not re.search(r"[a-z]", cand):
            return True
        if re.search(r"\d", cand):
            return True
        return False

    def _infer_type(self, name: str, context: str) -> str:
        """
        Infer a coarse type using simple heuristics from the local context.
        """
        tokens = set(name.split())
        # Direct token hints
        if tokens & PLACE_HINT_TOKENS:
            return "Place"
        if tokens & CHAR_HINT_TOKENS:
            return "Character"

        # Contextual cues
        ctx = context.lower()
        # If near pronouns or speech verbs, likely a Character
        if any(p in ctx for p in PRONOUNS) or any(v in ctx for v in SPEECH_VERBS):
            return "Character"

        # If near prepositions indicating location use, likely a Place
        # e.g. "in <Name>", "to <Name>", "from <Name>", "<Name> of <Something>"
        preps = [" in ", " to ", " from ", " at ", " into ", " onto "]
        if any(p in ctx for p in preps) or " of " in ctx:
            return "Place"

        # Fallback
        return "Entity"

    def extract(self, text: str) -> List[Dict]:
        """
        Extract entities from text and infer a coarse type.
        Returns: list of dicts [{name, type}]
        """
        t = self._normalize_space(text)
        cands = _CAP_SPAN.findall(t)
        filtered = []
        for cand in cands:
            if self._is_noise(cand):
                continue
            filtered.append(cand)

        # Deduplicate preserving order
        seen = set()
        unique = []
        for c in filtered:
            if c not in seen:
                seen.add(c)
                unique.append(c)

        # Cap per chunk to control noise
        unique = unique[: self.max_per_chunk]

        entities: List[Dict] = []
        for name in unique:
            ctx = self._window_context(t, name, radius=64)
            typ = self._infer_type(name, ctx)
            entities.append({"name": name, "type": typ})
        return entities