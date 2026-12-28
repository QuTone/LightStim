"""Detector annotations shared by construction, evaluation and simulation."""

POST_SELECT_TAG = "post-select"
_GROUP_PREFIX = POST_SELECT_TAG + ":"


def _group_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("postselect_group must be a nonempty string")
    return name


def postselect_detector_tag(name: str) -> str:
    """Build a named detector tag, retaining the original group spelling."""
    name = _group_name(name)
    if name in ("all", "tagged", "none"):
        raise ValueError(f"Detector group {name!r} is reserved for postselection")
    # The CLI interprets an integer or a comma-separated list as detector IDs.
    try:
        for part in name.split(","):
            int(part)
    except ValueError:
        return _GROUP_PREFIX + name
    raise ValueError(f"Detector group {name!r} looks like detector IDs")


def detector_group(tag: str) -> str | None:
    """Return a named postselection group, if present."""
    if tag.startswith(_GROUP_PREFIX):
        return _group_name(tag[len(_GROUP_PREFIX):])
    return None


def is_postselect_detector_tag(tag: str) -> bool:
    return tag == POST_SELECT_TAG or detector_group(tag) is not None
