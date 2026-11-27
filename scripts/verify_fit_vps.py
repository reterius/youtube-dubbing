#!/usr/bin/env python3
from src.textfit import shorten_english
from src.config import MAX_FIT_RETRIES, OVERLAP_GUARD_SEC, MIN_FIT_WORDS

print("shorten:", shorten_english("This is really very important news."))
print("MAX_FIT_RETRIES", MAX_FIT_RETRIES)
print("OVERLAP_GUARD_SEC", OVERLAP_GUARD_SEC)
print("MIN_FIT_WORDS", MIN_FIT_WORDS)
import src.synthesizer as s

assert hasattr(s, "_fit_segment")
print("vps ok")
