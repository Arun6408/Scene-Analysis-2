from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LabelSpace:
    class_to_idx: Dict[str, int]
    idx_to_class: List[str]


def hbd21_default_label_space() -> LabelSpace:
    """
    Maps folder names to the user-facing 4 classes.
    Folder names observed in this workspace:
      - assault_violence
      - gun_violence
      - sabotage_violence
      - normal_actions
    """
    idx_to_class = ["Assault", "Gun_Violence", "Sabotage", "Normal"]
    folder_to_class = {
        "assault_violence": "Assault",
        "gun_violence": "Gun_Violence",
        "sabotage_violence": "Sabotage",
        "normal_actions": "Normal",
    }
    class_to_idx = {c: i for i, c in enumerate(idx_to_class)}
    # expose for dataset building (folder -> idx)
    folder_to_idx = {k: class_to_idx[v] for k, v in folder_to_class.items()}
    return LabelSpace(class_to_idx=folder_to_idx, idx_to_class=idx_to_class)

