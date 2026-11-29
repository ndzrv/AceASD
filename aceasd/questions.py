"""Q-CHAT-10 (Quantitative Checklist for Autism in Toddlers, 10-item version).

Reference: Allison C, Auyeung B, Baron-Cohen S. "Toward brief 'Red Flags' for
autism screening: The Short Autism Spectrum Quotient and the Short Quantitative
Checklist in 1,000 cases and 3,000 controls." J Am Acad Child Adolesc
Psychiatry, 2012.

Scoring rule (as published by the Autism Research Centre, Cambridge):
  * Items A1-A9: the answers in the last three columns (e.g. "Sometimes",
    "Rarely", "Never") score 1 point, the first two score 0.
  * Item A10 is reverse-scored: the first three columns ("Always", "Usually",
    "Sometimes") score 1 point.
  * A total score greater than 3 (i.e. 4 or more) suggests the child should be
    referred for a multi-disciplinary assessment.
"""

from __future__ import annotations

from dataclasses import dataclass

FREQUENCY = ["Always", "Usually", "Sometimes", "Rarely", "Never"]
EASE = ["Very easy", "Quite easy", "Quite difficult", "Very difficult", "Impossible"]
POINTING = [
    "Many times a day",
    "A few times a day",
    "A few times a week",
    "Less than once a week",
    "Never",
]
WORDS = [
    "Very typical",
    "Quite typical",
    "Slightly unusual",
    "Very unusual",
    "My child doesn't speak",
]


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    hint: str
    options: list[str]
    reverse: bool = False

    def score(self, option_index: int) -> int:
        """Convert a 0-based answer index (0..4) to a 0/1 Q-CHAT-10 item score."""
        if not 0 <= option_index < len(self.options):
            raise ValueError(f"{self.key}: answer index {option_index} out of range")
        if self.reverse:
            return 1 if option_index <= 2 else 0
        return 1 if option_index >= 2 else 0


QUESTIONS: list[Question] = [
    Question("A1", "Does your child look at you when you call his/her name?",
             "Social response to name", FREQUENCY),
    Question("A2", "How easy is it for you to get eye contact with your child?",
             "Eye contact", EASE),
    Question("A3", "Does your child point to indicate that s/he wants something? "
             "(e.g. a toy that is out of reach)",
             "Pointing to request", POINTING),
    Question("A4", "Does your child point to share interest with you? "
             "(e.g. pointing at an interesting sight)",
             "Pointing to share interest", POINTING),
    Question("A5", "Does your child pretend? (e.g. care for dolls, talk on a toy phone)",
             "Pretend play", POINTING),
    Question("A6", "Does your child follow where you're looking?",
             "Joint attention", POINTING),
    Question("A7", "If you or someone else in the family is visibly upset, does your "
             "child show signs of wanting to comfort them? (e.g. stroking hair, hugging)",
             "Empathy / comforting", FREQUENCY),
    Question("A8", "Would you describe your child's first words as:",
             "Early language", WORDS),
    Question("A9", "Does your child use simple gestures? (e.g. wave goodbye)",
             "Gestures", POINTING),
    Question("A10", "Does your child stare at nothing with no apparent purpose?",
             "Purposeless staring", POINTING, reverse=True),
]

QUESTION_KEYS = [q.key for q in QUESTIONS]

# UI helpers: an illustration (emoji) and a plain-language tip for each item.
ICONS = {"A1": "📣", "A2": "👀", "A3": "👉", "A4": "✨", "A5": "🧸",
         "A6": "🧭", "A7": "🤗", "A8": "💬", "A9": "👋", "A10": "🌫️"}
TIPS = {
    "A1": "Call your child's name from across the room while they are playing. Do they turn to look at you?",
    "A2": "Think about everyday moments like feeding, playing or bath time. Does your child naturally look at your eyes?",
    "A3": "When something they want is out of reach, does your child point at it with one finger?",
    "A4": "Does your child point at things just to show you, such as a dog or an aeroplane, and then look at you?",
    "A5": "Pretend play means acting out ideas: feeding a teddy, 'cooking', or talking on a toy phone.",
    "A6": "Look at a toy across the room without pointing. Does your child turn to see what you are looking at?",
    "A7": "When someone is sad or hurt, does your child come over, look concerned or try to give a hug?",
    "A8": "Think about how your child started talking, compared with other children of the same age.",
    "A9": "Gestures include waving bye-bye, nodding, shaking the head, or blowing a kiss.",
    "A10": "This means staring into space for a while, not looking at anything in particular.",
}
REFERRAL_THRESHOLD = 3  # total score > 3 suggests referral


def score_answers(answer_indices: dict[str, int]) -> dict[str, int]:
    """Map {"A1": idx, ...} raw answer indices to {"A1": 0/1, ...} item scores."""
    missing = [k for k in QUESTION_KEYS if k not in answer_indices]
    if missing:
        raise ValueError(f"Missing answers for: {', '.join(missing)}")
    return {q.key: q.score(int(answer_indices[q.key])) for q in QUESTIONS}


def qchat_total(item_scores: dict[str, int]) -> int:
    return int(sum(item_scores[k] for k in QUESTION_KEYS))
