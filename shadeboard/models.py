from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class TileDescriptor:
    overall: tuple[float, float, float]
    p1: tuple[float, float, float]
    p2: tuple[float, float, float]
    p3: tuple[float, float, float]
    p4: tuple[float, float, float]


@dataclass
class TileGroup:
    group_id: int
    tiles: list[int]
    representative_color: tuple[float, float, float]


@dataclass
class Result:
    groups: list[TileGroup]
    descriptors: dict[int, TileDescriptor]

    def to_dict(self) -> dict:
        return {
            "groups": [
                {
                    "group_id": g.group_id,
                    "tiles": g.tiles,
                    "representative_color": list(g.representative_color),
                    **({"note": "outlier"} if g.group_id == -1 else {}),
                }
                for g in self.groups
            ]
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
