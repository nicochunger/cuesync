"""User-facing CueSync failures and stable process exit codes."""


class CueSyncError(Exception):
    """A handled failure that should be shown without a Python traceback."""

    exit_code = 2


class DependencyError(CueSyncError):
    """A required executable or Python dependency is unavailable."""

    exit_code = 3


class MediaError(CueSyncError):
    """FFmpeg/FFprobe could not inspect or decode the selected media."""

    exit_code = 4


class ModelError(CueSyncError):
    """The speech-to-text model could not load or transcribe audio."""

    exit_code = 5
