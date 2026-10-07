"""PDF pipeline, page limit (commit 0) -- one check for a list of page numbers.

Every per-page scan (rendering, orientation, text layer, annotations) takes
``pages``, counting from 1, and a per-document page limit (Phase 5) is built
on that. Before this check, ``iter_page_images`` took ``[1, 1]`` (page 1
scanned twice, its findings counted twice), ``[1.7]`` and ``[True]`` (both
quietly page 1) and ``"12"`` (pages 1 and 2). A page list is now either
right or refused, the same way everywhere.
"""
from __future__ import annotations

import numpy as np
import pytest

from deid_lab.pdf.pages import check_page_numbers


class TestAccepted:
    def test_none_is_every_page_in_order(self):
        assert check_page_numbers(None, 4) == (1, 2, 3, 4)

    def test_none_on_an_empty_document_is_no_pages(self):
        assert check_page_numbers(None, 0) == ()

    def test_the_order_given_is_kept(self):
        assert check_page_numbers([5, 2, 3], 6) == (5, 2, 3)

    def test_an_empty_list_is_no_pages_not_an_error(self):
        assert check_page_numbers([], 3) == ()

    def test_first_and_last_page_are_in_range(self):
        assert check_page_numbers([1, 3], 3) == (1, 3)

    @pytest.mark.parametrize("pages", [(2, 1), range(1, 3), iter([1, 2])])
    def test_any_iterable_of_whole_numbers(self, pages):
        assert sorted(check_page_numbers(pages, 3)) == [1, 2]

    def test_numpy_integers_count_as_whole_numbers(self):
        result = check_page_numbers(np.array([2, 1]), 3)
        assert result == (2, 1)
        assert all(type(n) is int for n in result)

    def test_returns_a_tuple(self):
        assert isinstance(check_page_numbers([1], 1), tuple)


class TestRefused:
    def test_a_repeated_page_is_refused(self):
        with pytest.raises(ValueError, match="more than once"):
            check_page_numbers([1, 2, 1], 3)

    @pytest.mark.parametrize("bad", [True, False])
    def test_true_and_false_are_not_page_numbers(self, bad):
        with pytest.raises(ValueError, match="whole number"):
            check_page_numbers([bad], 3)

    @pytest.mark.parametrize("bad", [1.0, 1.7, "1", None, b"1"])
    def test_anything_but_a_whole_number_is_refused(self, bad):
        with pytest.raises(ValueError, match="whole number"):
            check_page_numbers([bad], 3)

    @pytest.mark.parametrize("pages", ["12", b"12", "1"])
    def test_a_string_is_not_a_list_of_pages(self, pages):
        with pytest.raises(ValueError, match="list of page numbers"):
            check_page_numbers(pages, 20)

    @pytest.mark.parametrize("pages", [5, 2.0, object()])
    def test_a_single_number_or_non_iterable_is_refused(self, pages):
        with pytest.raises(ValueError, match="list of page numbers"):
            check_page_numbers(pages, 20)

    @pytest.mark.parametrize("bad", [0, -1, 4])
    def test_out_of_range_is_refused(self, bad):
        with pytest.raises(ValueError, match=r"outside 1\.\.3"):
            check_page_numbers([1, bad], 3)

    def test_any_page_of_an_empty_document_is_out_of_range(self):
        with pytest.raises(ValueError, match="outside"):
            check_page_numbers([1], 0)

    @pytest.mark.parametrize("count", [-1, 1.5, True, None, "3"])
    def test_page_count_must_be_a_whole_number_of_at_least_zero(self, count):
        with pytest.raises(ValueError, match="page_count"):
            check_page_numbers(None, count)

    def test_the_message_names_no_more_than_a_few_bad_pages(self):
        with pytest.raises(ValueError) as info:
            check_page_numbers(list(range(5, 1005)), 3)
        assert len(str(info.value)) < 200
