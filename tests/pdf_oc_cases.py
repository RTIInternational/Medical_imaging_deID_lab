"""PDFs with optional content (layers), each line's answer known, for 4b-H.

Test support, not shipped. S11 (``pdf_synth.py``) is one hidden layer, the
simplest case; a reader decides whether a layer is shown by several more
rules (PDF 32000 8.11.4, and pdfium's reading of them), and each case here
plants lines under one of those rules. A new synthetic set in
``pdf_synth.py`` would change the discovery and inventory counts across the
suite, so these are built here, in memory, one small page each.

Every case has a visible baseline line, then one line per rule at its own
height, 36 pt apart so no two lines' boxes touch. :data:`CASES` maps a case
name to ``(builder, expected)``: ``expected`` is ``{line text:
hidden_layer}`` -- True hidden, False shown, None for "cannot be decided
from the file" -- for every line on the page. The tests check the module
against ``expected`` **and** check every decided line against what pdfium
actually draws (dark pixels in the line's box), so ``expected`` cannot drift
from the renderer.

Nothing here is real: the names are made up for the cases.
"""
from __future__ import annotations

import io
from typing import Callable, Dict, List, Optional, Tuple

VISIBLE = "Visible line Robert Whitfield"
_TOP = 700
_STEP = 36


class Page:
    """One letter page with a font, built up line by line.

    ``ocg``/``ocmd`` add a group or a membership dictionary; ``prop`` names
    it in the page's ``/Properties``; ``line`` draws one line of text inside
    the given ``/OC`` marks (outermost first; any other tag as ``"/Span"``);
    ``form_line`` draws it inside a form XObject. ``build`` writes the
    ``/OCProperties`` and returns the bytes.
    """

    def __init__(self):
        from pypdf import PdfReader, PdfWriter
        from reportlab.pdfgen import canvas

        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=(612, 792), invariant=1)
        c.setFont("Helvetica", 11)
        c.drawString(72, _TOP, VISIBLE)
        c.showPage()
        c.save()
        self.writer = PdfWriter(clone_from=PdfReader(io.BytesIO(buf.getvalue())))
        self.page = self.writer.pages[0]
        self.resources = self.page["/Resources"].get_object()
        self.font = next(iter(self.resources["/Font"].get_object()))
        self.y = _TOP
        self.groups: List = []
        self._names = 0

    # ── objects ──
    def _add(self, obj):
        return self.writer._add_object(obj)

    def ocg(self, name: str, *, intent=None, usage=None, listed=True):
        from pypdf.generic import DictionaryObject, NameObject, TextStringObject

        d = DictionaryObject({NameObject("/Type"): NameObject("/OCG"),
                              NameObject("/Name"): TextStringObject(name)})
        if intent is not None:
            d[NameObject("/Intent")] = _pdf(intent)
        if usage is not None:
            d[NameObject("/Usage")] = _pdf(usage)
        ref = self._add(d)
        if listed:
            self.groups.append(ref)
        return ref

    def ocmd(self, ocgs=None, *, p=None, ve=None):
        from pypdf.generic import ArrayObject, DictionaryObject, NameObject

        d = DictionaryObject({NameObject("/Type"): NameObject("/OCMD")})
        if ocgs is not None:
            d[NameObject("/OCGs")] = ocgs if not isinstance(ocgs, list) else ArrayObject(ocgs)
        if p is not None:
            d[NameObject("/P")] = NameObject(p)
        if ve is not None:
            d[NameObject("/VE")] = _pdf(ve)
        return self._add(d)

    def prop(self, ref, resources=None) -> str:
        from pypdf.generic import DictionaryObject, NameObject

        resources = self.resources if resources is None else resources
        if "/Properties" not in resources:
            resources[NameObject("/Properties")] = DictionaryObject()
        self._names += 1
        name = f"/oc{self._names}"
        resources["/Properties"][NameObject(name)] = ref
        return name

    # ── content ──
    def _next_y(self) -> int:
        self.y -= _STEP
        return self.y

    def _bt(self, text: str, x: float, y: float) -> str:
        return f"BT {self.font} 11 Tf {x} {y} Td ({text}) Tj ET"

    @staticmethod
    def _wrap(body: str, marks) -> str:
        for mark in reversed(marks or ()):
            if mark.startswith("/oc"):
                body = f"/OC {mark} BDC {body} EMC"
            elif mark.startswith("<<"):
                body = f"/OC {mark} BDC {body} EMC"          # an inline dictionary
            else:
                body = f"{mark} BDC {body} EMC"
        return body

    def _append(self, content: str) -> None:
        from pypdf.generic import ArrayObject, NameObject, StreamObject

        stream = StreamObject()
        stream.set_data(content.encode("latin-1"))
        existing = self.page.raw_get("/Contents")
        parts = existing.get_object() if isinstance(existing.get_object(), list) else [existing]
        self.page[NameObject("/Contents")] = ArrayObject(list(parts) + [self._add(stream)])

    def line(self, text: str, marks=(), *, x: float = 72) -> None:
        self._append(self._wrap(self._bt(text, x, self._next_y()), marks))

    def pieces(self, pieces) -> None:
        """One baseline, several pieces: ``[(text, x, marks), ...]``."""
        y = self._next_y()
        self._append(" ".join(self._wrap(self._bt(t, x, y), m) for t, x, m in pieces))

    def form_line(self, text: str, *, oc=None, inner_marks=(), outer_marks=(),
                  nested: bool = False) -> None:
        """*text* drawn by a form XObject (inside another form if *nested*);
        *oc* is the form's own ``/OC``, *outer_marks* wrap the ``Do``."""
        from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject

        def form(content: str, resources, own_oc=None):
            from pypdf.generic import StreamObject

            fx = StreamObject()
            fx.set_data(content.encode("latin-1"))
            fx.update({NameObject("/Type"): NameObject("/XObject"),
                       NameObject("/Subtype"): NameObject("/Form"),
                       NameObject("/BBox"): ArrayObject([NumberObject(v) for v in (0, 0, 612, 792)]),
                       NameObject("/Resources"): resources})
            if own_oc is not None:
                fx[NameObject("/OC")] = own_oc
            return self._add(fx)

        inner_res = DictionaryObject({NameObject("/Font"): self.resources["/Font"]})
        marks = [self.prop(ref, inner_res) for ref in inner_marks]
        body = self._wrap(self._bt(text, 72, self._next_y()), marks)
        fx = form(body, inner_res, None if nested else oc)
        if nested:
            outer_res = DictionaryObject({NameObject("/XObject"): DictionaryObject(
                {NameObject("/Inner"): fx})})
            fx = form("q /Inner Do Q", outer_res, oc)
        if "/XObject" not in self.resources:
            self.resources[NameObject("/XObject")] = DictionaryObject()
        self._names += 1
        name = f"/Fx{self._names}"
        self.resources["/XObject"][NameObject(name)] = fx
        self._append(self._wrap(f"q {name} Do Q", [self.prop(r) for r in outer_marks]))

    # ── finishing ──
    def build(self, *, d: Optional[dict] = None, configs: Optional[list] = None,
              properties: bool = True) -> bytes:
        from pypdf.generic import ArrayObject, DictionaryObject, NameObject

        if properties:
            oc = DictionaryObject({NameObject("/OCGs"): ArrayObject(self.groups),
                                   NameObject("/D"): _pdf(d or {})})
            if configs is not None:
                oc[NameObject("/Configs")] = _pdf(configs)
            self.writer._root_object[NameObject("/OCProperties")] = oc
        out = io.BytesIO()
        self.writer.write(out)
        return out.getvalue()


def _pdf(value):
    """A pypdf object from plain Python: ``"/X"`` is a name, a pypdf object
    (a reference) is kept, dicts and lists recurse."""
    from pypdf.generic import (ArrayObject, DictionaryObject, NameObject, PdfObject,
                               TextStringObject)

    if isinstance(value, PdfObject):
        return value
    if isinstance(value, dict):
        return DictionaryObject({NameObject(k): _pdf(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return ArrayObject([_pdf(v) for v in value])
    if isinstance(value, str):
        return NameObject(value) if value.startswith("/") else TextStringObject(value)
    raise TypeError(type(value))


# ───────────────────────────────────────────────────────────── the cases ──
Expected = Dict[str, Optional[bool]]


def _off_list() -> Tuple[bytes, Expected]:
    """S11's rule, two layers: one in ``/D /OFF``, one not."""
    p = Page()
    on, off = p.ocg("Layer on"), p.ocg("Layer off")
    p.line("Layer on line Linda Castellano", [p.prop(on)])
    p.line("Layer off line Mary Jones", [p.prop(off)])
    return p.build(d={"/OFF": [off]}), {
        VISIBLE: False, "Layer on line Linda Castellano": False,
        "Layer off line Mary Jones": True}


def _base_state_off() -> Tuple[bytes, Expected]:
    """``/BaseState /OFF``: every layer is off unless the ``/ON`` list names it."""
    p = Page()
    a, b = p.ocg("A"), p.ocg("B")
    p.line("Listed on Paul Smith", [p.prop(a)])
    p.line("Not listed Karen Blake", [p.prop(b)])
    return p.build(d={"/BaseState": "/OFF", "/ON": [a]}), {
        VISIBLE: False, "Listed on Paul Smith": False, "Not listed Karen Blake": True}


def _on_list_overrides_nothing() -> Tuple[bytes, Expected]:
    """``/ON`` is applied before ``/OFF``: a layer in both is off."""
    p = Page()
    a = p.ocg("Both lists")
    p.line("In both lists Alan Price", [p.prop(a)])
    return p.build(d={"/ON": [a], "/OFF": [a]}), {VISIBLE: False,
                                                  "In both lists Alan Price": True}


def _ocmd_policy(policy: Optional[str], hidden: bool):
    """A membership dictionary with one policy over a layer on and one off.
    One per page: pdfium cannot give ``/P`` (a name) or ``/OCGs`` (an
    array), so two such dictionaries on a page look the same (see
    ``ocmd_look_alike``). No policy is ``/AnyOn``."""
    def build() -> Tuple[bytes, Expected]:
        p = Page()
        on, off = p.ocg("On"), p.ocg("Off")
        text = f"Policy {policy[1:] if policy else 'default'} Nina Ross"
        p.line(text, [p.prop(p.ocmd([on, off] if policy else [off], p=policy))])
        p.line("Group off itself Omar Diaz", [p.prop(off)])
        return p.build(d={"/OFF": [off]}), {VISIBLE: False, text: hidden,
                                            "Group off itself Omar Diaz": True}
    return build


def _ocmd_look_alike() -> Tuple[bytes, Expected]:
    """Two membership dictionaries with the same keys on one page, one shown
    and one hidden: the marks cannot be told apart, so both are unknown."""
    p = Page()
    on, off = p.ocg("On"), p.ocg("Off")
    p.line("Look alike AnyOn Linda Diaz", [p.prop(p.ocmd([on, off], p="/AnyOn"))])
    p.line("Look alike AllOn Mary Blake", [p.prop(p.ocmd([on, off], p="/AllOn"))])
    return p.build(d={"/OFF": [off]}), {VISIBLE: False, "Look alike AnyOn Linda Diaz": None,
                                        "Look alike AllOn Mary Blake": None}


def _ocmd_all_off() -> Tuple[bytes, Expected]:
    """The planner's variant: ``/AllOff`` over one layer that is on."""
    p = Page()
    a = p.ocg("A")
    p.line("OCMD AllOff Karen Blake", [p.prop(p.ocmd([a], p="/AllOff"))])
    return p.build(), {VISIBLE: False, "OCMD AllOff Karen Blake": True}


def _visibility_expression(label: str, ve: list, hidden: bool):
    """``/VE`` wins over ``/P`` and ``/OCGs`` (both say shown here). One per
    page, for the reason in :func:`_ocmd_policy`."""
    def build() -> Tuple[bytes, Expected]:
        p = Page()
        on, off = p.ocg("On"), p.ocg("Off")
        text = f"VE {label} Linda Price"
        swap = {"on": on, "off": off}

        def resolve(item):
            return [resolve(i) for i in item] if isinstance(item, list) else swap.get(item, item)

        p.line(text, [p.prop(p.ocmd([on], p="/AnyOn", ve=resolve(ve)))])
        return p.build(d={"/OFF": [off]}), {VISIBLE: False, text: hidden}
    return build


def _view_usage() -> Tuple[bytes, Expected]:
    """``/AS`` with the View event: the layer's own ``/Usage /View /ViewState``
    decides, over ``/BaseState``. A Print-only entry does not apply to the
    screen."""
    p = Page()
    viewed_off = p.ocg("Viewed off", usage={"/View": {"/ViewState": "/OFF"}})
    viewed_on = p.ocg("Viewed on", usage={"/View": {"/ViewState": "/ON"}})
    printed = p.ocg("Printed off", usage={"/Print": {"/PrintState": "/OFF"}})
    p.line("View state off Karen Price", [p.prop(viewed_off)])
    p.line("View state on Nina Smith", [p.prop(viewed_on)])
    p.line("Print state off Omar Ross", [p.prop(printed)])
    auto = [{"/Event": "/View", "/OCGs": [viewed_off, viewed_on], "/Category": ["/View"]},
            {"/Event": "/Print", "/OCGs": [printed], "/Category": ["/Print"]}]
    return p.build(d={"/OFF": [viewed_on], "/AS": auto}), {
        VISIBLE: False, "View state off Karen Price": True, "View state on Nina Smith": False,
        "Print state off Omar Ross": False}


def _nested() -> Tuple[bytes, Expected]:
    """Marks inside marks: hidden if any of them is."""
    p = Page()
    outer_off, inner_on = p.ocg("Outer off"), p.ocg("Inner on")
    outer_on, inner_off = p.ocg("Outer on"), p.ocg("Inner off")
    p.line("Nested outer off Omar Diaz", [p.prop(outer_off), "/Span <</Lang (en)>>",
                                          p.prop(inner_on)])
    p.line("Nested inner off Bea Price", [p.prop(outer_on), p.prop(inner_off)])
    p.line("Nested both on Paul Ross", [p.prop(outer_on), p.prop(inner_on)])
    return p.build(d={"/OFF": [outer_off, inner_off]}), {
        VISIBLE: False, "Nested outer off Omar Diaz": True, "Nested inner off Bea Price": True,
        "Nested both on Paul Ross": False}


def _mixed_line() -> Tuple[bytes, Expected]:
    """A hidden name on the same baseline as shown text, between two pieces."""
    p = Page()
    a = p.ocg("Inline")
    p.pieces([("Patient", 72, ()), ("Hidden Name", 140, (p.prop(a),)),
              ("seen 2024", 240, ())])
    return p.build(d={"/OFF": [a]}), {VISIBLE: False, "Patient": False, "Hidden Name": True,
                                      "seen 2024": False}


def _tight_mixed_line() -> Tuple[bytes, Expected]:
    """The hidden piece close enough to its neighbours to join one line with
    them if hidden and shown text were not kept apart."""
    p = Page()
    a = p.ocg("Inline")
    p.pieces([("Name:", 72, ()), ("Linda Ross", 110, (p.prop(a),)), ("DOB", 172, ())])
    return p.build(d={"/OFF": [a]}), {VISIBLE: False, "Name:": False, "Linda Ross": True,
                                      "DOB": False}


def _same_name() -> Tuple[bytes, Expected]:
    """Two layers called the same, one on and one off: pdfium's mark gives
    the name only, so neither line can be decided."""
    p = Page()
    a, b = p.ocg("Notes"), p.ocg("Notes")
    p.line("Twin one Alan Price", [p.prop(a)])
    p.line("Twin two Bea Price", [p.prop(b)])
    return p.build(d={"/OFF": [b]}), {VISIBLE: False, "Twin one Alan Price": None,
                                      "Twin two Bea Price": None}


def _same_name_same_state() -> Tuple[bytes, Expected]:
    """Two layers called the same and both off: every match agrees."""
    p = Page()
    a, b = p.ocg("Notes"), p.ocg("Notes")
    p.line("Twin off one Alan Ross", [p.prop(a)])
    p.line("Twin off two Bea Ross", [p.prop(b)])
    return p.build(d={"/OFF": [a, b]}), {VISIBLE: False, "Twin off one Alan Ross": True,
                                         "Twin off two Bea Ross": True}


def _form_oc() -> Tuple[bytes, Expected]:
    """A form XObject with its own ``/OC`` (off): pdfium does not say which
    form a text object came from, so the text inside is undecided."""
    p = Page()
    a = p.ocg("Form layer")
    p.form_line("Form layer text Nina Ross", oc=a)
    return p.build(d={"/OFF": [a]}), {VISIBLE: False, "Form layer text Nina Ross": None}


def _form_oc_on() -> Tuple[bytes, Expected]:
    """Every form's ``/OC`` on the page is shown: the text inside is decided."""
    p = Page()
    a = p.ocg("Form layer on")
    p.form_line("Form layer shown Mary Diaz", oc=a)
    return p.build(), {VISIBLE: False, "Form layer shown Mary Diaz": False}


def _form_marks() -> Tuple[bytes, Expected]:
    """Marks inside a form, a form drawn inside a hidden mark, and a form
    nested in a form with ``/OC``."""
    p = Page()
    off = p.ocg("Off")
    p.form_line("Mark inside form Paul Price", inner_marks=[off])
    p.form_line("Form inside mark Karen Ross", outer_marks=[off])
    p.form_line("Plain form Omar Smith")
    return p.build(d={"/OFF": [off]}), {
        VISIBLE: False, "Mark inside form Paul Price": True,
        "Form inside mark Karen Ross": True, "Plain form Omar Smith": False}


def _nested_form_oc() -> Tuple[bytes, Expected]:
    p = Page()
    off = p.ocg("Outer form off")
    p.form_line("Nested form text Alan Diaz", oc=off, nested=True)
    return p.build(d={"/OFF": [off]}), {VISIBLE: False, "Nested form text Alan Diaz": None}


def _not_a_layer_mark() -> Tuple[bytes, Expected]:
    """Other marked content -- tags, artifacts (corpus 07 and 08 have both)
    -- is not a layer, even with a property list in ``/Properties`` beside a
    real layer, so the page is read mark by mark."""
    from pypdf.generic import DictionaryObject, NameObject, TextStringObject

    p = Page()
    a = p.ocg("Off")
    span = p.prop(p._add(DictionaryObject({NameObject("/Lang"): TextStringObject("en")})))
    p.line("Span tagged Linda Smith", [f"/Span {span}"])
    p.line("Artifact tagged Mary Price", ["/Artifact <</Type /Pagination>>"])
    p.line("Real layer off Omar Blake", [p.prop(a)])
    # A tag whose property list is the hidden layer's own dictionary: still a
    # tag, and pdfium draws it.
    p.line("Tag on a layer dict Bea Smith", [f"/Span {p.prop(a)}"])
    return p.build(d={"/OFF": [a]}), {VISIBLE: False, "Span tagged Linda Smith": False,
                                      "Artifact tagged Mary Price": False,
                                      "Real layer off Omar Blake": True,
                                      "Tag on a layer dict Bea Smith": False}


def _no_properties() -> Tuple[bytes, Expected]:
    """``/OC`` marks but no ``/OCProperties``: nothing is optional, all shown."""
    p = Page()
    a = p.ocg("Orphan")
    p.line("No properties Paul Blake", [p.prop(a)])
    return p.build(properties=False), {VISIBLE: False, "No properties Paul Blake": False}


def _no_layers() -> Tuple[bytes, Expected]:
    """No optional content at all: the fast path."""
    p = Page()
    p.line("Plain line Karen Smith")
    return p.build(properties=False), {VISIBLE: False, "Plain line Karen Smith": False}


def _pdfium_rules() -> Tuple[bytes, Expected]:
    """pdfium's own readings, one line each (all measured by rendering)."""
    p = Page()
    expected = {VISIBLE: False}

    def add(text, marks, hidden):
        p.line(text, marks)
        expected[text] = hidden

    design = p.ocg("Design only", intent="/Design")
    add("Intent Design Paul Smith", [p.prop(design)], False)          # not a View group
    both = p.ocg("Design and View", intent=["/Design", "/View"])
    add("Intent array Mary Price", [p.prop(both)], True)
    unlisted = p.ocg("Unlisted", listed=False)
    add("Not in OCGs Linda Diaz", [p.prop(unlisted)], False)
    untyped = p.ocg("Untyped")
    del untyped.get_object()["/Type"]
    add("Untyped group Karen Ross", [p.prop(untyped)], True)        # no /Type is a group
    on = p.ocg("On")
    # Three membership dictionaries, each with its own set of keys.
    add("OCMD one group AllOff Omar Price", [p.prop(p.ocmd(on, p="/AllOff"))], False)
    add("OCMD no groups Alan Smith", [p.prop(p.ocmd(None, p="/AllOff"))], False)
    add("VE odd operator Nina Price", [p.prop(p.ocmd([on], ve=["/Xor", on]))], True)
    cfg = p.ocg("In a View config")
    add("Configs View off Mary Smith", [p.prop(cfg)], True)
    # The first /Configs entry with a View intent replaces /D (whose /OFF
    # would hide every line here); one with another intent is passed over.
    return p.build(d={"/OFF": [on, cfg]},
                   configs=[{"/Name": "print", "/Intent": "/Design", "/OFF": [on]},
                            {"/Name": "screen", "/Intent": "/View",
                             "/OFF": [design, both, untyped, cfg]}]), expected


def _auto_state() -> Tuple[bytes, Expected]:
    """``/AS`` adds nothing for pdfium's screen: a group it names with a
    ``/Usage /View`` but no ``/ViewState`` keeps the configuration's state,
    and a ``/ViewState`` applies with or without ``/AS`` (``view_usage``)."""
    p = Page()
    viewed = p.ocg("View usage", usage={"/View": {}})
    other = p.ocg("Not in AS", usage={"/View": {}})
    shown = p.ocg("Named, on", usage={"/View": {}})
    p.line("AS lists it Paul Diaz", [p.prop(viewed)])
    p.line("AS does not list it Nina Smith", [p.prop(other)])
    p.line("AS lists it and it is on Bea Smith", [p.prop(shown)])
    auto = [{"/Event": "/View", "/OCGs": [viewed, shown], "/Category": ["/View"]},
            {"/Event": "/Print", "/OCGs": [other], "/Category": ["/Print"]}]
    return p.build(d={"/OFF": [viewed, other], "/AS": auto}), {
        VISIBLE: False, "AS lists it Paul Diaz": True, "AS does not list it Nina Smith": True,
        "AS lists it and it is on Bea Smith": False}


def _configs_without_intent() -> Tuple[bytes, Expected]:
    """A ``/Configs`` entry without a View intent is not used: ``/D`` is."""
    p = Page()
    a = p.ocg("Cfg")
    p.line("Configs no intent Omar Smith", [p.prop(a)])
    return p.build(d={}, configs=[{"/OFF": [a]}]), {VISIBLE: False,
                                                     "Configs no intent Omar Smith": False}


def _usage_without_properties() -> Tuple[bytes, Expected]:
    """No ``/OCProperties``, but the group's own View usage is off: pdfium
    hides it anyway -- why the fast path is per page, not per document."""
    p = Page()
    a = p.ocg("Usage off", usage={"/View": {"/ViewState": "/OFF"}})
    p.line("Usage off no properties Linda Smith", [p.prop(a)])
    p.line("No mark at all Paul Ross")
    return p.build(properties=False), {VISIBLE: False, "Usage off no properties Linda Smith": True,
                                       "No mark at all Paul Ross": False}


def _no_default_config() -> Tuple[bytes, Expected]:
    """``/OCProperties`` with no ``/D``: every group is shown."""
    from pypdf.generic import ArrayObject, DictionaryObject, NameObject

    p = Page()
    a = p.ocg("No D")
    p.line("No default config Karen Diaz", [p.prop(a)], )
    p.writer._root_object[NameObject("/OCProperties")] = DictionaryObject(
        {NameObject("/OCGs"): ArrayObject(p.groups)})
    out = io.BytesIO()
    p.writer.write(out)
    return out.getvalue(), {VISIBLE: False, "No default config Karen Diaz": False}


def _base_state_unchanged() -> Tuple[bytes, Expected]:
    p = Page()
    a = p.ocg("Unchanged")
    p.line("BaseState Unchanged Bea Ross", [p.prop(a)])
    return p.build(d={"/BaseState": "/Unchanged"}), {VISIBLE: False,
                                                     "BaseState Unchanged Bea Ross": False}


#: name -> (builder, expected). See the module docstring.
CASES: Dict[str, Callable[[], Tuple[bytes, Expected]]] = {}
for _name, _builder in (("off_list", _off_list), ("base_state_off", _base_state_off),
                        ("on_and_off_lists", _on_list_overrides_nothing),
                        ("ocmd_any_on", _ocmd_policy("/AnyOn", False)),
                        ("ocmd_all_on", _ocmd_policy("/AllOn", True)),
                        ("ocmd_any_off", _ocmd_policy("/AnyOff", False)),
                        ("ocmd_all_off_two", _ocmd_policy("/AllOff", True)),
                        ("ocmd_default_policy", _ocmd_policy(None, True)),
                        ("ocmd_odd_policy", _ocmd_policy("/Sometimes", True)),
                        ("ocmd_look_alike", _ocmd_look_alike),
                        ("ocmd_all_off", _ocmd_all_off),
                        ("ve_not_off", _visibility_expression("not off", ["/Not", "off"], False)),
                        ("ve_not_on", _visibility_expression("not on", ["/Not", "on"], True)),
                        ("ve_and", _visibility_expression("and", ["/And", "on", "off"], True)),
                        ("ve_or", _visibility_expression("or", ["/Or", "off", "on"], False)),
                        ("ve_nested", _visibility_expression(
                            "nested", ["/And", "on", ["/Not", ["/Or", "off", "off"]]], False)),
                        ("view_usage", _view_usage), ("nested", _nested),
                        ("mixed_line", _mixed_line), ("tight_mixed_line", _tight_mixed_line),
                        ("same_name", _same_name), ("same_name_same_state", _same_name_same_state),
                        ("form_oc", _form_oc), ("form_oc_on", _form_oc_on),
                        ("form_marks", _form_marks), ("nested_form_oc", _nested_form_oc),
                        ("not_a_layer_mark", _not_a_layer_mark),
                        ("no_properties", _no_properties), ("no_layers", _no_layers),
                        ("pdfium_rules", _pdfium_rules), ("auto_state", _auto_state),
                        ("configs_without_intent", _configs_without_intent),
                        ("usage_without_properties", _usage_without_properties),
                        ("no_default_config", _no_default_config),
                        ("base_state_unchanged", _base_state_unchanged)):
    CASES[_name] = _builder


def build(name: str) -> Tuple[bytes, Expected]:
    """``(pdf bytes, expected)`` for the case *name*."""
    return CASES[name]()
