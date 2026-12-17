"""voice.md loader: the persona's authored identity document, read through the shared text read.

voice.md is a plain-text Markdown file, not JSON. ``json_io.read_text_result`` heals it the way ``json_io``'s HEAL recovery heals JSON
(a newest valid ``.bak`` is restored), with one difference: a damaged ``voice.md`` with no valid backup is left exactly as it is
and the starter template is used in memory (#838 spec 3.10), because the file is the persona's own writing and the offer to
salvage it is the user's.

OG reference: NellBrain stored voice via Modelfile SYSTEM block (frozen
into model weights by regenerate_modelfile.py). In companion-emergence
we keep it editable and hot-loadable per turn — the brain's voice can
evolve without a model rebuild.
"""

from __future__ import annotations

from pathlib import Path

from brain import prompt_strings
from brain.health.anomaly import BrainAnomaly
from brain.health.json_io import read_text_result

# Text externalized to prompt_strings.toml [chat.voice] (issue #129 stage 1).
DEFAULT_VOICE_TEMPLATE = prompt_strings.register("chat.voice.default_template")


def load_voice(persona_dir: Path) -> tuple[str, BrainAnomaly | None]:
    """Load voice.md as plain text through the shared text read.

    voice.md is treated as an atomic-rewrite identity file:
      - Missing → write + return DEFAULT_VOICE_TEMPLATE (no anomaly)
      - Damaged (NUL byte, bad UTF-8, empty) → restore the freshest valid .bak
      - Damaged with no valid backup → the file is left as it is; the template is returned
        (anomaly ``alarmed_unrecoverable``)

    Returns (voice_md_content_as_string, anomaly_or_None).
    """
    path = persona_dir / "voice.md"
    persona_name = persona_dir.name

    def _default() -> str:
        return DEFAULT_VOICE_TEMPLATE.format(persona_name=persona_name)

    # The persona folder is not passed yet: step 9 passes it at every read site (one alarm-log row per anomaly, B5Q3).
    res = read_text_result(path, default=_default, reset=False)
    return res.data, res.anomaly
