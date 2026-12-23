"""Shared conservative canonicalization for known evidence component labels."""

import re

_COMPONENT_CANONICAL_GROUPS: dict[str, tuple[str, ...]] = {
    "databaseconnectionpool": (
        "connection pool",
        "database connection pool",
        "PostgreSQL connection pool",
    ),
}


def normalize_component(value: str) -> str:
    """Normalize formatting and only the explicitly supported component aliases."""

    normalized = re.sub(r"[^a-z0-9]", "", value.casefold())
    for canonical, aliases in _COMPONENT_CANONICAL_GROUPS.items():
        if normalized == canonical or any(
            normalized == re.sub(r"[^a-z0-9]", "", alias.casefold()) for alias in aliases
        ):
            return canonical
    return normalized


def component_filter_values(value: str) -> list[str]:
    """Return exact stored strings in the same known canonical component group."""

    canonical = normalize_component(value)
    for group_canonical, aliases in _COMPONENT_CANONICAL_GROUPS.items():
        if canonical == group_canonical:
            return list(dict.fromkeys((value.strip(), *aliases)))
    return [value.strip()]
