from __future__ import annotations

import re
from dataclasses import dataclass

from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg


@dataclass
class OrderedContactSensorCfg(ContactSensorCfg):
    """Contact sensor that preserves the configured primary foot order."""

    def build(self) -> ContactSensor:
        return OrderedContactSensor(self)


class OrderedContactSensor(ContactSensor):
    def _resolve_primary_names(self, entities, match: ContactMatch) -> list[str]:
        if match.entity in (None, ""):
            if isinstance(match.pattern, str):
                return [match.pattern]
            return list(match.pattern)

        if match.entity not in entities:
            raise ValueError(
                f"Primary entity '{match.entity}' not found. "
                f"Available: {list(entities.keys())}"
            )
        ent = entities[match.entity]
        patterns = [match.pattern] if isinstance(match.pattern, str) else match.pattern

        if match.mode == "geom":
            _, names = ent.find_geoms(patterns, preserve_order=True)
        elif match.mode == "body":
            _, names = ent.find_bodies(patterns, preserve_order=True)
        elif match.mode == "subtree":
            _, names = ent.find_bodies(patterns, preserve_order=True)
            if not names:
                raise ValueError(
                    f"Primary subtree pattern '{match.pattern}' matched no bodies in "
                    f"'{match.entity}'"
                )
        else:
            raise ValueError("Primary mode must be one of {'geom','body','subtree'}")

        names = self._apply_excludes(names, match.exclude)
        if not names:
            raise ValueError(
                f"Primary pattern '{match.pattern}' (after excludes) matched "
                f"no names in '{match.entity}'"
            )
        return names

    @staticmethod
    def _apply_excludes(names: list[str], excludes: tuple[str, ...]) -> list[str]:
        if not excludes:
            return names

        exclude_patterns = []
        exclude_exact = set()
        for exc in excludes:
            if any(c in exc for c in r".*+?[]{}()\|^$"):
                exclude_patterns.append(re.compile(exc))
            else:
                exclude_exact.add(exc)
        if exclude_exact:
            names = [name for name in names if name not in exclude_exact]
        if exclude_patterns:
            names = [
                name
                for name in names
                if not any(pattern.search(name) for pattern in exclude_patterns)
            ]
        return names
