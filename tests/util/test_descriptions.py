# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from pathlib import Path

import pytest

from util import descriptions


@pytest.mark.parametrize(("kingdom", "has_soil"), [("Plantae", True), ("Fungi", True), (None, True), ("Animalia", False)])
def test_only_animals_have_no_soil_section(monkeypatch, kingdom, has_soil):
    monkeypatch.setattr(descriptions, "build_location_text", lambda *a, **k: "")
    monkeypatch.setattr(descriptions, "build_soil_lines", lambda *a, **k: [{"body": "Usually acidic soil"}])
    profile = descriptions.build_description_profile(
        "1", hierarchy={}, storage=None, loc_taxa_path=Path("unused"), scope_by_level={},
        numerical_stats={"phh2o": {"mean": 55.0}}, kingdom=kingdom,
    )
    assert ("soil" in [s["id"] for s in profile["sections"]]) is has_soil
