"""Tag-matching syntax for a recipe's ``REMOVE`` lines.

``REMOVE contains:<pattern>`` names the tags to delete.  The pattern is matched
against a tag's bare hex id -- ``f"{group:04x}{elem:04x}"``, lowercase,
zero-padded, with no parentheses or comma -- so ``(0050,0010)`` is tested as
``00500010``.

Two spellings are accepted.

Tag spec (preferred)
--------------------
``gggg,eeee`` with ``x`` as a single-hex-digit wildcard::

    0010,0010     exactly PatientID
    6000,xxxx     every element in group 6000
    200d,xxxx     every element in group 200d

Regex
-----
Anything else is compiled as a regular expression::

    ^50.{6}$            group 50xx
    ^60.{2}[34]000$     overlay data and overlay comments
    ^.{3}[13579].{4}$   odd group number, i.e. any private tag

Why matching is full, not prefix
--------------------------------
Both spellings are applied with :meth:`re.Pattern.fullmatch`.

The original implementation used :func:`re.match`, which anchors only at the
start of the string.  A pattern written as a bare ``6000`` -- the obvious way
to try to name one tag -- therefore matched *every* element in group 6000,
because ``re.match`` stopped comparing after four characters.  Silently
removing a whole group when one tag was meant is the wrong direction for a
de-identification tool to fail in, but it is invisible: the run reports
success either way.

Under ``fullmatch`` that bare ``6000`` matches nothing at all, and removing a
whole group has to be written as ``6000,xxxx`` -- stated, not inferred.  The
three anchored ``^...$`` regexes above are unaffected, since full matching is
what they already asked for.
"""
from __future__ import annotations

import re

__all__ = ["TAG_SPEC_RE", "compile_tag_pattern"]

# gggg,eeee -- four hex digits or 'x' wildcards, a comma, four more.
TAG_SPEC_RE = re.compile(r"([0-9a-fx]{4}),([0-9a-fx]{4})", re.IGNORECASE)


# 9c: ``is_tag_spec`` removed -- exported in ``__all__`` and called by
# nothing. ``compile_tag_pattern`` below makes the same distinction
# internally, which is why the predicate never found a caller.


def compile_tag_pattern(pattern: str) -> "re.Pattern[str]":
    """Compile a ``REMOVE`` pattern for matching an 8-hex-digit tag id.

    Apply the result with ``fullmatch``, never ``match``.

    Args:
        pattern: A ``gggg,eeee`` tag spec or a regular expression.

    Returns:
        A compiled pattern to test against ``f"{group:04x}{elem:04x}"``.

    Raises:
        re.error: if *pattern* is neither a tag spec nor a valid regex.
    """
    spec = TAG_SPEC_RE.fullmatch(pattern.strip())
    if spec:
        digits = spec.group(1) + spec.group(2)
        body = "".join(
            "[0-9a-f]" if char in "xX" else char.lower() for char in digits
        )
        return re.compile(body)
    return re.compile(pattern)
