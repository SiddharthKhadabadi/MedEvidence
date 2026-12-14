
import re
import unicodedata

from nltk.stem import PorterStemmer


stemmer = PorterStemmer()


def clean_text(text):

    # Normalise Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Remove invisible characters
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")
    text = text.replace("\u00ad", "")

    # Normalise whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def lexical_tokenize(text, use_stemming=False):

    text = clean_text(text).lower()

    # Preserve decimal numbers, percentages,
    # hyphenated words and medical terminology
    tokens = re.findall(
        r"\d+(?:\.\d+)?%?"
        r"|[^\W_]+(?:[-'][^\W_]+)*"
        r"|[<>≤≥±=]",
        text
    )

    if use_stemming:

        tokens = [
            stemmer.stem(token)
            if token.isalpha()
            else token
            for token in tokens
        ]

    return tokens


def semantic_preprocess(text):

    # Preserve casing, punctuation,
    # numbers and sentence structure
    return clean_text(text)
