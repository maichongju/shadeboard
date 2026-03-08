import json

from shadeboard.models import Result, TileDescriptor, TileGroup


def _make_result():
    desc = TileDescriptor(
        overall=(50.0, 5.0, -5.0),
        p1=(48.0, 4.0, -4.0),
        p2=(51.0, 5.5, -5.5),
        p3=(49.0, 5.0, -4.5),
        p4=(52.0, 5.5, -6.0),
    )
    group = TileGroup(group_id=0, tiles=[1, 2], representative_color=(50.0, 5.0, -5.0))
    outlier_group = TileGroup(group_id=-1, tiles=[3], representative_color=(30.0, 0.0, 0.0))
    return Result(groups=[group, outlier_group], descriptors={1: desc, 2: desc, 3: desc})


def test_to_dict_structure():
    result = _make_result()
    d = result.to_dict()
    assert "groups" in d
    assert len(d["groups"]) == 2


def test_to_dict_outlier_note():
    result = _make_result()
    d = result.to_dict()
    outlier = next(g for g in d["groups"] if g["group_id"] == -1)
    assert outlier.get("note") == "outlier"


def test_to_dict_no_note_for_normal_group():
    result = _make_result()
    d = result.to_dict()
    normal = next(g for g in d["groups"] if g["group_id"] == 0)
    assert "note" not in normal


def test_to_json_valid():
    result = _make_result()
    parsed = json.loads(result.to_json())
    assert "groups" in parsed


def test_representative_color_is_list():
    result = _make_result()
    d = result.to_dict()
    for g in d["groups"]:
        assert isinstance(g["representative_color"], list)
        assert len(g["representative_color"]) == 3
