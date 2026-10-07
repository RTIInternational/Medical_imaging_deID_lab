"""Page selection: one check for a list of page numbers, used by every scan.

Every per-page step of the PDF review -- rendering, orientation, the text
layer, annotations -- takes ``pages``, counting from 1, with ``None`` meaning
every page. A per-document page limit (Phase 5) is built on that: the runner
works out which pages to scan, and the scans never see the limit itself.

So a page list is either right or refused, the same way everywhere. Before
this check, ``iter_page_images`` took ``[1, 1]`` (page 1 scanned twice, its
findings counted twice), ``[1.7]`` and ``[True]`` (both quietly page 1) and
``"12"`` (pages 1 and 2).
"""
from __future__ import annotations

import numbers
from typing import Iterable, Optional, Tuple

__all__ = ["check_page_numbers"]

#: How many offending pages a message names; a list of thousands helps no one.
_SHOWN = 5


def _whole(value: object) -> bool:
    # bool is an Integral, and True is not page 1.
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _shown(values) -> str:
    head = ", ".join(repr(v) for v in values[:_SHOWN])
    return head + (f", ... ({len(values)} in all)" if len(values) > _SHOWN else "")


def check_page_numbers(pages: Optional[Iterable[int]],
                       page_count: int) -> Tuple[int, ...]:
    """The pages to visit, in the order given, or ``ValueError``.

    ``None`` is every page, ``1..page_count``. Otherwise *pages* must be an
    iterable (not a string) of whole numbers -- ``True``/``False`` and floats
    are refused -- each within ``1..page_count`` and none repeated. An empty
    list is no pages, not an error. NumPy integers are accepted and returned
    as ``int``.
    """
    if not _whole(page_count) or page_count < 0:
        raise ValueError(f"page_count must be a whole number of at least 0, not {page_count!r}")
    if pages is None:
        return tuple(range(1, int(page_count) + 1))
    if isinstance(pages, (str, bytes, bytearray)):
        raise ValueError(f"pages must be a list of page numbers, not the string {pages!r}")
    try:
        given = list(pages)
    except TypeError:
        raise ValueError(
            f"pages must be a list of page numbers, not {type(pages).__name__}") from None

    wrong = [n for n in given if not _whole(n)]
    if wrong:
        raise ValueError(f"page numbers must be whole numbers counting from 1; "
                         f"got {_shown(wrong)}")
    result = tuple(int(n) for n in given)
    outside = [n for n in result if not 1 <= n <= page_count]
    if outside:
        raise ValueError(f"page numbers {_shown(outside)} are outside 1..{page_count}")
    seen, repeated = set(), []
    for n in result:
        if n in seen and n not in repeated:
            repeated.append(n)
        seen.add(n)
    if repeated:
        raise ValueError(f"page numbers {_shown(repeated)} are listed more than once")
    return result
