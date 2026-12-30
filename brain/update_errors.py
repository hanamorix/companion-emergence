"""The error of a one-time update that no later update depends on (#1058). See ``brain.folder_updates``."""


class IndependentUpdateError(Exception):
    """Raised by an update that converts nothing: the later ones still run."""
