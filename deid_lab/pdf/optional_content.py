"""Which text-layer characters sit in a hidden optional-content layer.

PDF pipeline, Phase 4b-H (operator decision 2026-10-12). A layer (an
optional-content group, OCG) can be off when a document opens: a viewer --
and pdfium's renderer, so the image scan -- draws nothing in it, yet
pdfium's text page still holds its text (S11, 2026-10-08), so scan 2 reads
and reports it. A reviewer must be able to tell that a finding is not on the
page anyone sees. This module says, per text object, whether pdfium hides it:
``True`` hidden, ``False`` shown, ``None`` when it cannot be told. Only
optional content: text drawn invisibly (render mode 3, an OCR layer) is
another matter and is not marked here.

Whether a layer is shown -- pdfium's rules, checked against its renderer
------------------------------------------------------------------------
The rules are pdfium's for the screen (``CPDF_OCContext``, View usage), not
only the specification's. Each was confirmed by rendering a constructed case
(``tests/pdf_oc_cases.py``) and looking for ink:

* **A group** (``/Type /OCG``, or no ``/Type``) whose ``/Intent`` does not
  include ``/View`` or ``/All`` is shown. Else its own ``/Usage /View
  /ViewState`` decides when present -- even with no ``/OCProperties`` and
  no ``/AS``: pdfium applies the View usage directly, which is all an
  ``/AS`` entry for the View event could do (an ``/AS`` naming a group with
  no ``/ViewState`` changes nothing; measured). Else, a group not in
  ``/OCProperties /OCGs`` is shown. Else the configuration decides: the first
  ``/Configs`` entry whose ``/Intent`` includes ``/View`` or ``/All``, if
  any, otherwise ``/D``; ``/BaseState`` (only ``OFF`` turns groups off),
  then ``/ON``, then ``/OFF`` -- so a group in both is off. Values are
  compared exactly: ``/Off`` is not ``/OFF``, and ``/Usage /Design`` is
  ignored (both measured).
* **A membership dictionary** (any other ``/Type``): ``/VE`` when present
  (``/Not``, ``/And``, ``/Or``; anything else is hidden); else ``/OCGs`` --
  absent: shown; one group: that group (``/P`` ignored); an array: ``/P``
  (default ``/AnyOn``; an unknown policy hides).
* **A text object** is hidden if *any* ``OC`` mark on it is hidden -- marks
  nest -- or on any form object drawing it: ``/OC /x BDC /Fm Do EMC`` marks
  the form object only, not the text inside it (measured). Only marks named
  ``OC`` count: corpus 07 and 08 carry ``Artifact``, ``Figure`` and ``Span``
  marks.

Telling which layer a mark is
-----------------------------
pdfium gives the mark's name and its dictionary's keys, and the value of a
string or integer key -- never which object it is, and never a name value
(``/Type``, ``/P``). So a mark is matched against every ``/Properties``
entry the page can reach (its resources, and each form XObject's, at any
depth): same keys, same readable values. If every match gives the same
answer, that is the answer; if they disagree (two layers called the same, one
on, one off) or nothing matches, it is unknown.

Text inside a form XObject is found by walking pdfium's form objects and
matching pointers. A form's own ``/OC`` hides everything it draws, but
pdfium does not say which XObject a form object is: so when any form the
page can reach has an ``/OC`` that is not plainly shown, text inside a form
(not already hidden by a mark) is unknown.

Fast paths and failures
-----------------------
A page that can reach no ``/Properties`` entry and no form ``/OC`` has
nothing optional: every character is ``False`` and no mark is read. When
pypdf could not read the document (METADATA_UNREADABLE), nothing can be
matched: a character with an ``OC`` mark, or inside a form, is unknown, the
rest ``False``.

Known limit: an ``OC`` mark with an inline dictionary is shown by pdfium;
here it matches nothing (unknown) or, if a ``/Properties`` entry has the
same keys and strings, takes that entry's answer.
"""
from __future__ import annotations

import ctypes
from typing import Dict, List, Optional, Tuple

import pypdfium2.raw as pdfium_c
from pypdf.generic import NameObject, NullObject

from .document import PdfDocumentHandle

__all__ = ["OptionalContent", "PageLayers"]

_MAX_DEPTH = 32                 # pdfium's own limit for /VE nesting
_MAX_FORMS = 10_000


def _resolved(value):
    return value.get_object() if hasattr(value, "get_object") else value


def _idnum(value) -> Optional[int]:
    return getattr(value, "idnum", None)


def _name(value) -> str:
    """A PDF name or string as text, without the slash."""
    value = _resolved(value)
    return str(value)[1:] if str(value).startswith("/") else ("" if value is None else str(value))


def _has_intent(holder, element: str, default: str) -> bool:
    """pdfium's ``HasIntent``."""
    intent = _resolved(holder.get("/Intent"))
    if intent is None:
        return element == default
    if isinstance(intent, list):
        return any(_name(i) in ("All", element) for i in intent)
    return _name(intent) in ("All", element)


def _refs(array) -> set:
    array = _resolved(array)
    if not isinstance(array, list):
        return set()
    return {_idnum(item) for item in array if _idnum(item) is not None}


# ───────────────────────────────────────────────────────── the document ──
class OptionalContent:
    """The document's optional-content rules. Use :meth:`read`."""

    def __init__(self, reader):
        self._reader = reader
        self._properties = None
        self._listed: set = set()
        self._config = None
        self._cache: Dict[int, bool] = {}
        if reader is None:
            return
        try:
            root = _resolved(reader.trailer["/Root"])
            props = _resolved(root.get("/OCProperties"))
        except Exception:  # noqa: BLE001 -- a catalogue pypdf cannot read: nothing matches
            props = None
        if hasattr(props, "get"):
            self._properties = props
            self._listed = _refs(props.get("/OCGs"))
            self._config = self._pick_config(props)

    @classmethod
    def read(cls, handle: PdfDocumentHandle) -> "OptionalContent":
        """The rules of *handle*'s document, read with pypdf (no page is loaded)."""
        return cls(handle.pypdf)

    @property
    def present(self) -> bool:
        """True when the catalogue has ``/OCProperties``."""
        return self._properties is not None

    @staticmethod
    def _pick_config(props):
        configs = _resolved(props.get("/Configs"))
        if isinstance(configs, list):
            for entry in configs:
                entry = _resolved(entry)
                if hasattr(entry, "get") and _has_intent(entry, "View", ""):
                    return entry
        default = _resolved(props.get("/D"))
        return default if hasattr(default, "get") else None

    # ── one group ──
    def _from_config(self, ref: Optional[int]) -> bool:
        if self._properties is None or ref is None or ref not in self._listed:
            return True
        config = self._config
        if config is None:
            return True
        state = _name(config.get("/BaseState", "/ON")) != "OFF"
        if ref in _refs(config.get("/ON")):
            state = True
        if ref in _refs(config.get("/OFF")):
            state = False
        return state

    def group_shown(self, group) -> bool:
        """pdfium's ``GetOCGVisible`` for a group (a reference or a dictionary)."""
        ref = _idnum(group)
        if ref is not None and ref in self._cache:
            return self._cache[ref]
        shown = self._group_shown(_resolved(group), ref)
        if ref is not None:
            self._cache[ref] = shown
        return shown

    def _group_shown(self, group, ref) -> bool:
        if not hasattr(group, "get"):
            return False
        if not _has_intent(group, "View", "View"):
            return True
        usage = _resolved(group.get("/Usage"))
        view = _resolved(usage.get("/View")) if hasattr(usage, "get") else None
        if hasattr(view, "get") and "/ViewState" in view:
            return _name(view.get("/ViewState")) != "OFF"
        return self._from_config(ref)

    # ── a group or a membership dictionary ──
    def shown(self, entry) -> bool:
        """pdfium's ``CheckOCGDictVisible``: is content under *entry* drawn?"""
        d = _resolved(entry)
        if not hasattr(d, "get"):
            return True
        if _name(d.get("/Type", "/OCG")) == "OCG":
            return self.group_shown(entry)
        ve = _resolved(d.get("/VE"))
        if isinstance(ve, list):
            return self._expression(ve, 0)
        policy = _name(d.get("/P", "/AnyOn"))
        members = _resolved(d.get("/OCGs"))
        if members is None:
            return True
        if hasattr(members, "get"):
            return self.group_shown(d.get("/OCGs"))
        if not isinstance(members, list):
            return True
        state = policy in ("AllOn", "AllOff")
        seen = False
        for member in members:
            if not hasattr(_resolved(member), "get"):
                continue
            seen = True
            on = self.group_shown(member)
            if (policy == "AnyOn" and on) or (policy == "AnyOff" and not on):
                return True
            if (policy == "AllOn" and not on) or (policy == "AllOff" and on):
                return False
        return not seen or state

    def _expression(self, expression: list, level: int) -> bool:
        if level > _MAX_DEPTH or not expression:
            return False
        operator = _name(expression[0])

        def item(value) -> Optional[bool]:
            value_r = _resolved(value)
            if hasattr(value_r, "get"):
                return self.group_shown(value)
            if isinstance(value_r, list):
                return self._expression(value_r, level + 1)
            return None

        if operator == "Not":
            if len(expression) < 2:
                return False
            result = item(expression[1])
            return False if result is None else not result
        if operator not in ("Or", "And"):
            return False
        value = False
        for i, operand in enumerate(expression[1:], start=1):
            if isinstance(_resolved(operand), (type(None), NullObject)):
                continue
            result = bool(item(operand))
            value = result if i == 1 else (value or result if operator == "Or"
                                           else value and result)
        return value

    def hidden_count(self) -> int:
        """Groups and membership dictionaries that hide content by default:
        every listed group that is off, and every ``/Properties`` entry or
        form ``/OC`` a page can reach that is hidden. Each object once."""
        if self._reader is None:
            return 0
        listed = _resolved(self._properties.get("/OCGs")) if self.present else None
        hidden = {_idnum(group) for group in (listed if isinstance(listed, list) else ())
                  if _idnum(group) is not None and not self.group_shown(group)}
        for page in self._reader.pages:
            entries, forms = _reachable(page)
            for entry in list(entries) + list(forms):
                ref = _idnum(entry)
                if ref is not None and not self.shown(entry):
                    hidden.add(ref)
        return len(hidden)

    # ── one page ──
    def page(self, pdfium_page, number: int) -> "PageLayers":
        """The layers of page *number* (from 1), loaded in pdfium as *pdfium_page*."""
        if self._reader is None:
            return PageLayers(self, pdfium_page, None, None, unreadable=True)
        try:
            entries, forms = _reachable(self._reader.pages[number - 1])
        except Exception:  # noqa: BLE001 -- a page pypdf cannot walk: as if unreadable
            return PageLayers(self, pdfium_page, None, None, unreadable=True)
        return PageLayers(self, pdfium_page, entries, forms, unreadable=False)


def _reachable(page) -> Tuple[List, List]:
    """Every ``/Properties`` entry the page's content can reach, and every
    form XObject ``/OC``: the page's resources, then each form's, any depth."""
    entries, forms, seen = [], [], set()
    stack = [page]
    while stack and len(seen) < _MAX_FORMS:
        holder = stack.pop()
        resources = _resolved(holder.get("/Resources"))
        if not hasattr(resources, "get"):
            continue
        properties = _resolved(resources.get("/Properties"))
        if hasattr(properties, "values"):
            entries.extend(properties.values())
        xobjects = _resolved(resources.get("/XObject"))
        if not hasattr(xobjects, "values"):
            continue
        for ref in xobjects.values():
            key = _idnum(ref)
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
            xobject = _resolved(ref)
            if not hasattr(xobject, "get") or _name(xobject.get("/Subtype")) != "Form":
                continue
            if xobject.get("/OC") is not None:
                forms.append(xobject.get("/OC"))
            stack.append(xobject)
    return entries, forms


# ──────────────────────────────────────────────────────────── one page ──
def _wide(call) -> str:
    size = ctypes.c_ulong(0)
    if not call(None, 0, ctypes.byref(size)) or size.value == 0:
        return ""
    buffer = (ctypes.c_ushort * (size.value // 2 + 1))()
    call(buffer, ctypes.sizeof(buffer), ctypes.byref(size))
    return bytes(buffer)[:size.value].decode("utf-16-le", "replace").rstrip("\x00")


def _address(pointer) -> int:
    return ctypes.cast(pointer, ctypes.c_void_p).value or 0


def _oc_marks(obj) -> List[Dict[str, object]]:
    """Each ``OC`` mark on a page object: key -> value (a string, an int, or
    the type code when pdfium cannot give the value)."""
    marks = []
    for i in range(max(pdfium_c.FPDFPageObj_CountMarks(obj), 0)):
        mark = pdfium_c.FPDFPageObj_GetMark(obj, i)
        if not mark:
            continue
        if _wide(lambda b, s, n: pdfium_c.FPDFPageObjMark_GetName(mark, b, s, n)) != "OC":
            continue
        params: Dict[str, object] = {}
        for k in range(max(pdfium_c.FPDFPageObjMark_CountParams(mark), 0)):
            key = _wide(lambda b, s, n: pdfium_c.FPDFPageObjMark_GetParamKey(mark, k, b, s, n))
            raw = key.encode("utf-8")
            kind = pdfium_c.FPDFPageObjMark_GetParamValueType(mark, raw)
            if kind == pdfium_c.FPDF_OBJECT_STRING:
                params[key] = _wide(lambda b, s, n: pdfium_c.FPDFPageObjMark_GetParamStringValue(
                    mark, raw, b, s, n))
            elif kind == pdfium_c.FPDF_OBJECT_NUMBER:
                value = ctypes.c_int()
                ok = pdfium_c.FPDFPageObjMark_GetParamIntValue(mark, raw, ctypes.byref(value))
                params[key] = value.value if ok else ("type", kind)
            else:
                params[key] = ("type", kind)
        marks.append(params)
    return marks


def _signature_matches(entry, params: Dict[str, object]) -> bool:
    d = _resolved(entry)
    if not hasattr(d, "keys"):
        return False
    keys = {str(k)[1:] for k in d.keys()}
    if keys != set(params):
        return False
    for key, want in params.items():
        if isinstance(want, tuple):
            continue                                  # pdfium cannot give this value
        have = _resolved(d.get("/" + key))
        if isinstance(want, int):                     # pdfium reads a real as its integer part
            if isinstance(have, bool) or not isinstance(have, (int, float)) or \
                    int(have) != want:
                return False
        else:
            if isinstance(have, bytes):
                have = have.decode("latin-1")
            if not isinstance(have, str) or isinstance(have, NameObject) or str(have) != want:
                return False
    return True


class PageLayers:
    """Per text object of one page: hidden (True), shown (False), unknown (None).

    Made by :meth:`OptionalContent.page`; :meth:`hidden` is asked per
    character with ``FPDFText_GetTextObject``'s object and caches by object.
    """

    def __init__(self, content: OptionalContent, pdfium_page, entries, forms, *,
                 unreadable: bool):
        self._content = content
        self._unreadable = unreadable
        self._entries = list(entries or ())
        self._cache: Dict[int, Optional[bool]] = {}
        self.fast = not unreadable and not self._entries and not forms
        self._forms_risky = any(content.shown(f) is not True for f in forms or ())
        self._parents: Dict[int, Tuple[object, ...]] = {}
        if not self.fast:
            self._walk(pdfium_page)

    def _walk(self, pdfium_page) -> None:
        raw = getattr(pdfium_page, "raw", pdfium_page)
        stack = [(pdfium_c.FPDFPage_GetObject(raw, i), ())
                 for i in range(max(pdfium_c.FPDFPage_CountObjects(raw), 0))]
        while stack and len(self._parents) < 1_000_000:
            obj, parents = stack.pop()
            if not obj:
                continue
            if parents:
                self._parents[_address(obj)] = parents
            if pdfium_c.FPDFPageObj_GetType(obj) == pdfium_c.FPDF_PAGEOBJ_FORM:
                inner = parents + (obj,)
                stack.extend((pdfium_c.FPDFFormObj_GetObject(obj, i), inner)
                             for i in range(max(pdfium_c.FPDFFormObj_CountObjects(obj), 0)))

    def _mark_hidden(self, params: Dict[str, object]) -> Optional[bool]:
        states = {self._content.shown(e) for e in self._entries if _signature_matches(e, params)}
        if len(states) != 1:
            return None                           # nothing matches, or matches disagree
        return not states.pop()

    def hidden(self, text_object) -> Optional[bool]:
        """Whether *text_object* (an ``FPDF_PAGEOBJECT``) is in a hidden layer."""
        if self.fast or not text_object:
            return False
        key = _address(text_object)
        if key in self._cache:
            return self._cache[key]
        parents = self._parents.get(key, ())
        marks = [m for obj in (text_object,) + parents for m in _oc_marks(obj)]
        if self._unreadable:
            result = None if (marks or parents) else False
        else:
            states = [self._mark_hidden(m) for m in marks]
            if True in states:
                result = True
            elif None in states or (parents and self._forms_risky):
                result = None
            else:
                result = False
        self._cache[key] = result
        return result
