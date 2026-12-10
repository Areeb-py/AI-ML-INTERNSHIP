"""The middle step of the pipeline: understand the transcript and write a reply.

This is a tiny rule-based assistant. It normalises the text, finds what the
speaker wants (an 'intent') from keywords, and composes a reply in the same
language. Week 13 replaces rules like these with a large language model.
"""
import re
import sys
from datetime import datetime

# Checked in this order: a real request (time, date) wins over a greeting,
# so "Hello, what time is it?" is answered with the time.
INTENT_KEYWORDS = {
    "time": ["time", "clock", "وقت", "بجے"],
    "date": ["date", "what day", "تاریخ"],
    "thanks": ["thank", "thanks", "شکریہ"],
    "greeting": ["hello", "hi", "good morning", "salaam", "السلام", "سلام", "ہیلو"],
}

URDU_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def normalise(text):
    """Trim, collapse spaces, and lower-case the Latin letters."""
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def contains(text, keyword):
    # English keywords must match whole words ('hi' must not match 'this');
    # Urdu keywords are matched as they are.
    if keyword.isascii():
        return re.search(rf"\b{re.escape(keyword)}\b", text) is not None
    return keyword in text


def detect_intent(text):
    for intent, keywords in INTENT_KEYWORDS.items():
        if any(contains(text, keyword) for keyword in keywords):
            return intent
    return "echo"


def reply(text, language="en", now=None):
    now = now or datetime.now()
    clean = normalise(text)
    intent = detect_intent(clean)
    words = len(clean.split())

    if language == "ur":
        responses = {
            "greeting": "وعلیکم السلام! میں آپ کی کیا مدد کر سکتا ہوں؟",
            "time": f"اس وقت {now.strftime('%H:%M').translate(URDU_DIGITS)} بجے ہیں۔",
            "date": f"آج کی تاریخ {now.strftime('%d-%m-%Y').translate(URDU_DIGITS)} ہے۔",
            "thanks": "آپ کا بھی شکریہ!",
            "echo": f"آپ نے کہا: {text}",
        }
    else:
        responses = {
            "greeting": "Hello! How can I help you?",
            "time": f"It is {now.strftime('%I:%M %p').lstrip('0')}.",
            "date": f"Today is {now.strftime('%A, %d %B %Y')}.",
            "thanks": "You are welcome!",
            "echo": f"You said {words} words: {text}",
        }

    return {"clean_text": clean, "intent": intent, "reply": responses[intent]}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")       # Urdu text on Windows consoles
    for sample, lang in [("Hello there", "en"), ("What time is it?", "en"),
                         ("The weather is lovely today", "en"), ("کیا آپ مجھے وقت بتا سکتے ہیں؟", "ur")]:
        print(lang, sample, "->", reply(sample, lang))
