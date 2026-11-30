import html
import re

import emoji
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0


def clean_text(text):
    """Remove links and markup noise; turn emojis into words so their meaning is kept."""
    text = html.unescape(text or "")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"@\w+|\bu/[\w-]+", " ", text)
    text = emoji.demojize(text, delimiters=(" :", ": "))
    return re.sub(r"\s+", " ", text).strip()


def language(text):
    if len(text.split()) < 3:
        return "unknown"
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"
