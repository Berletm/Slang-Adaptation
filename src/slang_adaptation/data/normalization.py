import html
import re
import unicodedata


def normalize(s):
    s = html.unescape(unicodedata.normalize("NFKC", s))
    return " ".join(
        "".join(
            " " if unicodedata.category(x) in {"Cc", "Cf"} else x for x in s
        ).split()
    )


def key(s):
    return " ".join(unicodedata.normalize("NFKC", s).lower().split())


PREFIX = re.compile(
    r"^(?:sure[,!]\s*)?here(?:'s| is) (?:the |a )?(?:english )?(?:translation|translated text)(?: of (?:the |your )?text)?\s*:\s*",
    re.IGNORECASE,
)
