"""Keep documentation discovery within a known publisher's domain."""

import re

DOCUMENT_HOST = re.compile(r"^(?:docs?|documentation|help|support|kb)\.", re.I)

_DOCUMENT_TERM_ALIASES = {
    "translate": "translation", "translated": "translation", "translating": "translation",
    "localize": "translation", "localized": "translation", "localization": "translation",
    "localise": "translation", "localised": "translation", "localisation": "translation",
    "multilingual": "translation",
    "printable": "print", "printed": "print", "printing": "print",
    "exhibition": "exhibit", "exhibitions": "exhibit",
}


def document_topic_word(word: str) -> str:
    """Normalize retrieval hints only; a match still needs a fetched excerpt."""
    singular = word[:-1] if word.endswith("s") and not word.endswith(("ss", "us")) else word
    return _DOCUMENT_TERM_ALIASES.get(word, _DOCUMENT_TERM_ALIASES.get(singular, singular))


def publisher_document_host(host: str, publisher: str) -> bool:
    host, publisher = (part.casefold().removeprefix("www.") for part in (host, publisher))
    return bool(publisher and (host == publisher or (host.endswith(f".{publisher}") and DOCUMENT_HOST.match(host))))
