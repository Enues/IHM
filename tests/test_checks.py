"""Unit tests for deterministic contrast, geometry, button style, and heuristic checks."""

from __future__ import annotations

import numpy as np

from checks.contrast import check_contrast, compute_contrast_ratio, relative_luminance
from checks.geometry import check_alignment_and_spacing, check_geometry, check_target_sizes
from checks.heuristics import check_heuristics
from checks.style_consistency import check_button_style_consistency
from state import UIElement


def test_contrast_wcag_math_and_pale_placeholder() -> None:
    assert round(relative_luminance((0, 0, 0)), 4) == 0.0
    assert round(relative_luminance((255, 255, 255)), 4) == 1.0
    assert round(compute_contrast_ratio((0, 0, 0), (255, 255, 255)), 2) == 21.0
    assert round(compute_contrast_ratio((255, 255, 255), (255, 255, 255)), 2) == 1.0

    # Synthetic white image with pale gray text strokes inside an input box
    img = np.full((120, 400, 3), 255, dtype=np.uint8)
    img[35:55, 40:200] = (175, 182, 192)  # pale gray placeholder strokes (~2.0:1)

    el = UIElement(
        id="el-in-1",
        type="input",
        bbox=(20, 20, 300, 50),
        text="Enter here",
        metadata={"is_placeholder_like": True, "label_text": "Name"},
    )
    issues = check_contrast(img, [el])
    assert len(issues) == 1
    assert issues[0].category == "low_contrast"
    assert issues[0].is_possible_issue is True
    assert issues[0].limitation_note is not None


def test_contrast_high_contrast_passes() -> None:
    img = np.full((120, 400, 3), 255, dtype=np.uint8)
    img[30:55, 40:180] = (20, 25, 35)  # crisp dark text (>14:1)
    el = UIElement(
        id="el-lbl-1",
        type="label",
        bbox=(20, 20, 200, 45),
        text="Full Name",
    )
    assert check_contrast(img, [el]) == []


def test_geometry_target_size_flag_and_pass() -> None:
    small_btn = UIElement(id="b1", type="button", bbox=(10, 10, 28, 24), text="Go")
    ok_btn = UIElement(id="b2", type="button", bbox=(80, 10, 140, 46), text="SUBMIT")
    issues = check_target_sizes([small_btn, ok_btn])
    assert len(issues) == 1
    assert issues[0].category == "target_size"
    assert issues[0].element_ids == ["b1"]


def test_geometry_alignment_flag_and_pass() -> None:
    aligned = [
        UIElement(id="i1", type="input", bbox=(100, 100, 300, 44), text=""),
        UIElement(id="i2", type="input", bbox=(101, 170, 300, 44), text=""),
        UIElement(id="i3", type="input", bbox=(100, 240, 300, 44), text=""),
    ]
    assert check_alignment_and_spacing(aligned) == []

    misaligned = [
        UIElement(id="i1", type="input", bbox=(100, 100, 300, 44), text=""),
        UIElement(id="i2", type="input", bbox=(135, 170, 300, 44), text=""),
        UIElement(id="i3", type="input", bbox=(100, 240, 300, 44), text=""),
    ]
    issues = check_alignment_and_spacing(misaligned)
    assert any(i.category == "alignment_spacing" for i in issues)

    # check_geometry wrapper should run cleanly
    assert isinstance(check_geometry(aligned), list)


def test_button_style_consistency_flags_mismatch_and_passes_consistent() -> None:
    mismatched = [
        UIElement(
            id="b1",
            type="button",
            bbox=(100, 400, 150, 46),
            text="SUBMIT",
            dominant_colors=[(26, 102, 204), (255, 255, 255)],
            border_radius_estimate=0.0,
        ),
        UIElement(
            id="b2",
            type="button",
            bbox=(280, 400, 150, 46),
            text="Cancel",
            dominant_colors=[(22, 160, 133), (255, 255, 255)],
            border_radius_estimate=22.0,
        ),
    ]
    issues = check_button_style_consistency(mismatched)
    assert len(issues) == 1
    assert issues[0].category == "button_inconsistency"
    assert issues[0].severity == "Medium"

    consistent = [
        UIElement(
            id="b1",
            type="button",
            bbox=(100, 400, 150, 46),
            text="Submit",
            dominant_colors=[(26, 102, 204), (255, 255, 255)],
            border_radius_estimate=8.0,
        ),
        UIElement(
            id="b2",
            type="button",
            bbox=(280, 400, 150, 46),
            text="Cancel",
            dominant_colors=[(235, 238, 242), (30, 30, 30)],
            border_radius_estimate=8.0,
        ),
    ]
    assert check_button_style_consistency(consistent) == []


def test_heuristics_missing_required_and_feedback() -> None:
    bad_form = [
        UIElement(id="l1", type="label", bbox=(100, 80, 50, 16), text="Name"),
        UIElement(id="i1", type="input", bbox=(100, 100, 300, 44), text="Enter here"),
        UIElement(id="l2", type="label", bbox=(100, 160, 50, 16), text="Date"),
        UIElement(id="i2", type="input", bbox=(100, 180, 300, 44), text="DD/MM/YYYY"),
        UIElement(id="l3", type="label", bbox=(100, 240, 50, 16), text="Email"),
        UIElement(id="i3", type="input", bbox=(100, 260, 300, 44), text="Enter here"),
        UIElement(id="b1", type="button", bbox=(100, 330, 140, 46), text="SUBMIT"),
    ]
    issues = check_heuristics(bad_form)
    cats = {i.category for i in issues}
    assert "missing_required_indicator" in cats
    assert "ambiguous_label" in cats
    assert "missing_feedback" in cats
    fb = [i for i in issues if i.category == "missing_feedback"][0]
    assert fb.is_possible_issue is True
    assert fb.limitation_note is not None

    good_form = [
        UIElement(id="t1", type="text", bbox=(100, 40, 200, 20), text="Step 1 of 2 - All * fields required"),
        UIElement(id="l1", type="label", bbox=(100, 80, 60, 16), text="Name *"),
        UIElement(id="i1", type="input", bbox=(100, 100, 300, 44), text="Jane Doe"),
        UIElement(id="l2", type="label", bbox=(100, 160, 60, 16), text="Email *"),
        UIElement(id="i2", type="input", bbox=(100, 180, 300, 44), text="jane@example.edu"),
        UIElement(id="l3", type="label", bbox=(100, 240, 60, 16), text="Program *"),
        UIElement(id="i3", type="input", bbox=(100, 260, 300, 44), text="Computer Science"),
        UIElement(id="b1", type="button", bbox=(100, 330, 140, 46), text="Submit"),
    ]
    assert check_heuristics(good_form) == []
