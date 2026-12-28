"""LoRA weight-retrain MECHANISM for the judge self-tune's mid-RAM-tier
grade (F2c inc5a, reworked in inc7; spec `f2c-judge-selftune-spec.md` §5
["LoRA (mid)", merge-each-week], §4 [eval + guardrail, via
`judge_eval.run_champion_challenger`'s `retrain_fn` contract], AC6 [champion/
challenger + rollback]), plus the per-persona tuned-judge STORE helpers.

ONE EVOLVING MODEL, MERGED EACH WEEK (F2c inc7, OWNER 2026-09-25 "go with
merging each week"): a LoRA week starts from the persona's CURRENT model (its
own plain checkpoint, or the base judge if it has never been weight-tuned),
wraps it with `peft.get_peft_model`, trains, and merges the adapter back into
the weights IN MEMORY (`merge_and_unload`). Only the merged PLAIN checkpoint
is ever saved; no adapter is kept between weeks, and nothing in this codebase
saves or reloads an adapter. Serving and re-scoring load plain checkpoints
through `judge_full_ft.load_full_scorer`.

TORCH-SCOPED, LAZY (I6): `torch`/`sentence_transformers`/`peft`/`datasets`
are imported LAZILY, function-scoped inside `build_lora_retrain_fn`'s body,
never at this module's top level, mirroring
`relevance_judge.TorchCrossEncoderJudge`'s convention. Importing this module
never pulls torch into `sys.modules`. The store helpers at the bottom are
plain filesystem code and never load a model. `peft` and `datasets` are base
dependencies (Roy 2026-09-24); they are imported lazily only for
torch-scoping, so a missing one is a broken install, surfaced plainly.

HISTORY, sbert bug #3980 (inc5a verdict, superseded in inc7): a LoRA
`CrossEncoder` trained with `modules_to_save` could not be reloaded through
transformers' native `load_adapter` on this stack (sentence-transformers
6.1.0, transformers 5.17.0, peft 0.21.0): the adapter-name prefix of the
trained head is dropped and the head is silently re-initialized, while
`peft.PeftModel.from_pretrained` restored it. inc5-6 therefore reloaded
adapters only through peft and kept a strict-xfail tripwire on the native
path. Since inc7 merges every LoRA week in memory and saves only the merged
plain checkpoint, no adapter is ever saved or reloaded, the reload bug has no
path left to bite, and the adapter reload code and its tripwire were removed
(spec §5 "SUPERSEDED 2026-09-25 by the merge ruling"). The merged head is
the trained head (verified by the inc7 merge round-trip tests).
"""

from __future__ import annotations

import contextlib
import logging
import re
import shutil
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

from brain import tunables
from brain.health import question_notice
from brain.health.json_io import read_text_result
from brain.health.report import report_io_fault
from brain.health.unreadable import read_fault
from brain.memory.relevance_judge import label_for_score
from brain.utils.atomic_write import BadContentError, parse_json_bytes, save_with_backup_text
from brain.utils.file_ops import list_dir, read_bytes_stat, safetensors_damage, stat_path
from brain.utils.log_throttle import warn_throttled, without_messages

logger = logging.getLogger(__name__)


class PointerRead(NamedTuple):
    """What `read_pointer` answers: how the pointer reads, the name it holds, and whether the checkpoint it names holds the old
    adapter layout (looked for only when the pointer names a stored checkpoint). `damaged` is the pointer's own damage,
    `bad_checkpoint` that of the checkpoint it names, and `damaged_file` the file found damaged there, so that it is not looked
    for again. An `unreadable` one carries a name when the fault was met on the checkpoint of that name."""

    state: Literal["absent", "ok", "damaged", "unreadable", "bad_checkpoint"]
    name: str | None
    adapter: bool = False
    damaged_file: str | None = None

# ---------------------------------------------------------------------------
# Tunables (I3/I7) — shares the `judge_selftune.*` namespace with
# judge_selftune.py/judge_eval.py (one F2c feature, per those modules' own
# convention). PROVISIONAL placeholder defaults (per BUILD instructions):
# the real values are F2c inc5's timed LoRA dry-run's job, not this
# increment's — these exist only so the knobs are live/overridable from
# day one rather than being retrofitted later.
# ---------------------------------------------------------------------------

LORA_RANK_DEFAULT: int = tunables.register(
    "judge_selftune.lora_rank", 8,
    description="Size of the add-on layers used when the memory judge is retrained the lightweight way.",
)
LORA_EPOCHS_DEFAULT: int = tunables.register(
    "judge_selftune.lora_epochs", 1,
    description="How many passes the lightweight judge retrain makes over its examples.",
)

# Max sequence length for training (`build_lora_retrain_fn`'s `CrossEncoder`)
# — and, because the merged checkpoint is saved through
# `CrossEncoder.save_pretrained`, which persists `max_length` in the saved
# config, also for serving/re-scoring through `judge_full_ft.load_full_scorer`.
# One source for both sides, so the train-time and serve-time tokenizations
# cannot skew (F2c inc5b, task item 5; inc7 moved the serve side from the
# removed adapter scorer to the saved checkpoint's own config). The full-FT
# tier reads the same tunable. PROVISIONAL 512 (the practical bge-reranker
# sequence length); the real value is the deferred timed dry-run's job,
# overridable meanwhile.
LORA_MAX_LENGTH_DEFAULT: int = tunables.register(
    "judge_selftune.lora_max_length", 512,
    description="Longest stretch of text, in tokens, the memory judge reads when trained and when used.",
)

# `(query, doc, label)` triple — label is "relevant" or "irrelevant", the
# EFFECTIVE (Haiku-over-local) label per judge_eval.py's docstring / spec
# AC4. This module never sees "unknown"/"error" rows — the caller (inc5b's
# data-assembly step) is responsible for filtering those out before
# building `train_items`, mirroring `judge_eval.split_train_test`'s own
# content-agnostic, caller-filters-first posture.
LabeledTriple = tuple[str, str, str]

# Real bge-reranker-v2-m3 LoRA module names (F2c inc5b, task item 6 — the
# recon inc5a's own docstring flagged as owed). CONFIG-ONLY recon of the
# local cached checkpoint (the real model is NEVER loaded — deferred to real
# HW): `BAAI/bge-reranker-v2-m3`'s config.json declares
# `architectures=["XLMRobertaForSequenceClassification"]`,
# `model_type="xlm-roberta"`. For that architecture:
#   - LoRA attention targets = peft 0.21.0's own
#     `TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING["xlm-roberta"]`
#     == `["query", "value"]` (matched by name suffix, so they resolve
#     under sbert's CrossEncoder wrapper prefix regardless of the wrapper);
#   - the sequence-classification head kept fully trainable
#     (`modules_to_save`) = transformers 5.17.0's
#     `XLMRobertaForSequenceClassification.classifier`
#     (an `XLMRobertaClassificationHead`) == `"classifier"` (NOT `"score"`;
#     the tiny GPT2 test model's `.score` head is a DIFFERENT architecture
#     used only to exercise the mechanism; `get_peft_model` +
#     `merge_and_unload` carry any `modules_to_save` head into the merged
#     weights regardless of its name).
# These are architecture facts tied to `model_tier.MODEL_RELEVANCE_JUDGE`:
# swapping the judge to a NON-xlm-roberta model requires updating them here
# (a deliberate code change, not a silent tunable override that could
# misconfigure the LoRA target modules invisibly). The inc5b tick-lifecycle
# wiring passes these as `build_lora_retrain_fn`'s required
# `target_modules`/`modules_to_save` args.
BGE_RERANKER_LORA_TARGET_MODULES: tuple[str, ...] = ("query", "value")
BGE_RERANKER_LORA_MODULES_TO_SAVE: tuple[str, ...] = ("classifier",)


def _label_to_float(label: str) -> float:
    """"relevant" -> 1.0, "irrelevant" -> 0.0 — `BinaryCrossEntropyLoss`'s
    expected target encoding (matches `relevance_judge.label_for_score`'s
    own two-label vocabulary; any other string is a caller bug, not
    silently coerced)."""
    if label == "relevant":
        return 1.0
    if label == "irrelevant":
        return 0.0
    raise ValueError(f"LabeledTriple label must be 'relevant' or 'irrelevant', got {label!r}")


def _dataset_from_triples(triples: Sequence[LabeledTriple]) -> Any:
    from datasets import Dataset  # base dep (F2c inc5b-2); lazy for torch-scoping only

    return Dataset.from_dict(
        {
            "sentence1": [q for q, _d, _l in triples],
            "sentence2": [d for _q, d, _l in triples],
            "label": [_label_to_float(label) for _q, _d, label in triples],
        }
    )


# ---------------------------------------------------------------------------
# Training entrypoint (spec §5 "LoRA (mid)"): CrossEncoder + peft
# `get_peft_model(LoraConfig)` + BinaryCrossEntropyLoss via the sbert 6.1.0
# CrossEncoderTrainer (the CURRENT training entrypoint for this installed
# version — CrossEncoder's older `.fit()` is a deprecated thin wrapper OVER
# this same trainer), then an in-memory `merge_and_unload` (F2c inc7).
# ---------------------------------------------------------------------------


def build_lora_retrain_fn(
    start_model_path: str | Path,
    *,
    target_modules: Sequence[str],
    modules_to_save: Sequence[str],
    cache_dir: str | Path | None = None,
    lora_rank: int | None = None,
    lora_alpha: int | None = None,
    epochs: int | None = None,
    max_length: int | None = None,
    activation_fn: Callable[[Any], Any] | None = None,
    save_dir: str | Path | None = None,
) -> Callable[[Sequence[LabeledTriple]], Callable[[tuple[str, str]], str]]:
    """Build a `retrain_fn` matching `judge_eval.run_champion_challenger`'s
    `Callable[[Sequence[Any]], Callable[[Any], str]]` contract.

    `start_model_path` (F2c inc7): the model this week's update is applied ON
    TOP OF (spec §1) — the persona's own plain checkpoint dir, or the base
    judge's model id when the persona has never been weight-tuned. Never the
    base by default: the caller (`judge_selftune._training_start`) decides.

    Calling `retrain_fn(train_items)` loads a FRESH `CrossEncoder` from
    `start_model_path`, wraps its underlying transformers model with
    `peft.get_peft_model(LoraConfig(...))` (`lora_rank`/`lora_alpha`/`epochs`
    resolved from tunables when not passed), trains it on `train_items` via
    `BinaryCrossEntropyLoss`, then MERGES the adapter into the weights in
    memory (`merge_and_unload`) — spec §5, OWNER 2026-09-25 "go with merging
    each week". The returned label-fn scores the MERGED model, i.e. exactly
    the model that is saved and would serve.

    `save_dir`: when set, the merged model is saved there as a PLAIN
    checkpoint via `CrossEncoder.save_pretrained` (no adapter files; it
    reloads with a plain `CrossEncoder(save_dir)` / `load_full_scorer`), so the
    tick can, only on an AC6 ACCEPT, swap it into the persona's pointer.
    `None` = no save. No adapter is written anywhere at any point.

    `target_modules`/`modules_to_save`: REQUIRED, no defaults — the LoRA
    target attention modules and the classification head module name(s) kept
    fully trainable, passed straight through to `peft.LoraConfig`.

    Never called with `test_items` (AC5 no-leakage contract, enforced by the
    caller — `judge_eval.run_champion_challenger`).
    """

    def retrain_fn(train_items: Sequence[LabeledTriple]) -> Callable[[tuple[str, str]], str]:
        # Lazy imports (module docstring: never at this module's top level,
        # to keep torch scoped to actually RUNNING training — I6).
        from peft import LoraConfig, get_peft_model
        from sentence_transformers import CrossEncoder
        from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
        from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
        from sentence_transformers.cross_encoder.training_args import (
            CrossEncoderTrainingArguments,
        )

        from brain.memory.relevance_judge import offline_load_kwargs

        resolved_rank = (
            lora_rank
            if lora_rank is not None
            else tunables.get_tunable("judge_selftune.lora_rank", LORA_RANK_DEFAULT)
        )
        resolved_alpha = lora_alpha if lora_alpha is not None else resolved_rank * 2
        resolved_epochs = (
            epochs
            if epochs is not None
            else tunables.get_tunable("judge_selftune.lora_epochs", LORA_EPOCHS_DEFAULT)
        )
        # Train/serve tokenization parity: the CrossEncoder truncates training
        # inputs at this length, and `save_pretrained` persists it in the
        # merged checkpoint's config, which `load_full_scorer` reloads.
        resolved_max_length = (
            max_length
            if max_length is not None
            else tunables.get_tunable("judge_selftune.lora_max_length", LORA_MAX_LENGTH_DEFAULT)
        )

        # S81 owner ruling (Roy, RAM-spike-fix ledger, "CPU everywhere
        # (Recommended)"): CPU on every platform, never MPS — see
        # relevance_judge.TorchCrossEncoderJudge.__init__ for the full
        # rationale (no MPS-specific release call, low-memory-Mac OOM risk).
        model = CrossEncoder(
            str(start_model_path),
            cache_folder=str(cache_dir) if cache_dir is not None else None,
            config_kwargs={"num_labels": 1},
            max_length=resolved_max_length,
            activation_fn=activation_fn if activation_fn is not None else (lambda x: x),
            device="cpu",
            **offline_load_kwargs(str(start_model_path), cache_dir),
        )
        lora_config = LoraConfig(
            r=resolved_rank,
            lora_alpha=resolved_alpha,
            target_modules=list(target_modules),
            modules_to_save=list(modules_to_save),
            task_type="SEQ_CLS",
        )
        # Wrap the CrossEncoder's own loaded transformers model in place
        # (`model[0]` is sbert's Transformer module; `.model` is the HF
        # model it runs) — one load of the start weights, no second copy.
        model[0].model = get_peft_model(model[0].model, lora_config)

        dataset = _dataset_from_triples(train_items)
        loss_fn = BinaryCrossEntropyLoss(model)

        import tempfile

        with tempfile.TemporaryDirectory(prefix="judge_lora_train_") as scratch_dir:
            args = CrossEncoderTrainingArguments(
                output_dir=scratch_dir,
                num_train_epochs=resolved_epochs,
                per_device_train_batch_size=min(8, max(1, len(train_items))),
                report_to=[],
                logging_steps=1_000_000,  # effectively silent; caller doesn't want HF's own logging noise
                save_strategy="no",
                disable_tqdm=True,
                # S81: Trainer._setup_devices resolves its OWN device
                # independently of the model's constructed device and would
                # otherwise move it to MPS if available — use_cpu=True keeps
                # training on CPU too.
                use_cpu=True,
            )
            trainer = CrossEncoderTrainer(model=model, args=args, train_dataset=dataset, loss=loss_fn)
            trainer.train()

        # Merge the trained adapter (incl. the `modules_to_save` head) into the
        # weights IN MEMORY; from here on the model is a plain transformers
        # model and nothing adapter-shaped exists (spec §5 merge ruling).
        model[0].model = model[0].model.merge_and_unload()

        if save_dir is not None:
            model.save_pretrained(str(save_dir))

        def label_fn(item: tuple[str, str]) -> str:
            query, document = item[0], item[1]
            raw_score = float(model.predict([(query, document)], activation_fn=lambda x: x)[0])
            # Route through relevance_judge.label_for_score — the single
            # source of truth for turning a raw judge logit into a label
            # (default slope=1.0/intercept=0.0: relevant iff sigmoid(raw)
            # >= 0.5, i.e. raw >= 0.0). `is_ambiguous` is discarded: the
            # champion/challenger eval (AC6) wants a single hard label.
            provisional_label, _is_ambiguous = label_for_score(raw_score)
            return provisional_label

        return label_fn

    return retrain_fn


# ---------------------------------------------------------------------------
# Per-persona tuned-judge store (F2c inc5b-2; ONE lineage since inc7, spec
# §5 "One stored tuned model per persona"). TORCH-FREE, filesystem-only —
# these never load a model. The persona's single tuned judge lives under
# `champion_dir(persona_dir)` as a PLAIN merged/fine-tuned checkpoint in a
# versioned subdir (the `adapter-` name prefix is historical: since inc7 no
# adapter is ever stored) plus a `current` POINTER FILE naming the active
# subdir. Persist = write a fresh staged subdir, then atomically repoint
# `current` (write-temp + atomic replace on the same filesystem, through brain.utils.atomic_write). A mid-tick crash
# resolves `current` to the last-known-good checkpoint; an incomplete staged
# subdir is orphaned scratch, never served, and is reaped by the next tick
# (`reap_unreferenced`). No per-tier stores, no sibling pointers.
# ---------------------------------------------------------------------------

_CHAMPION_POINTER = "current"
_ADAPTER_PREFIX = "adapter-"
_ADAPTER_CONFIG_FILE = "adapter_config.json"
#: the JSON files that the libraries save with a checkpoint (#838 3.10), each judged where it is there
_CHECKPOINT_JSON = frozenset(
    {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "modules.json",
        "sentence_bert_config.json",
        "config_sentence_transformers.json",
    }
)
#: the weights under the names the libraries write: one file or several, safetensors or `.bin`
_SAFETENSORS_WEIGHTS = re.compile(r"model(-\d{5}-of-\d{5})?\.safetensors")
_BIN_WEIGHTS = re.compile(r"pytorch_model(-\d{5}-of-\d{5})?\.bin")


def champion_dir(persona_dir: str | Path) -> Path:
    """The per-persona tuned-judge root: `persona_dir/models/relevance_judge/`
    (spec §5). Does not create it."""
    return Path(persona_dir) / "models" / "relevance_judge"


def resolve_current_checkpoint(persona_dir: str | Path, *, read: PointerRead | None = None) -> Path | None:
    """The persona's CURRENT tuned judge (F2c inc7): the plain checkpoint dir
    its `current` pointer names, or `None` = the shared base judge (never
    weight-tuned, the pointer is absent/unreadable/dangling, or the checkpoint is damaged — absent-safe,
    I9). The single source of truth for BOTH the weekly tick (what this week
    trains from and what the champion is) and the daily calibration tick's
    serve path. `read`: a `read_pointer` result the caller already has, used
    instead of reading again.

    A dir holding `adapter_config.json` (the never-shipped inc5/inc6 LoRA
    adapter layout) is NOT a plain checkpoint and is treated as unresolvable
    (→ base), so it is never handed to the plain-checkpoint loader. Fail-soft:
    never raises."""
    root = champion_dir(persona_dir)
    read = read or read_pointer(root, persona_dir=persona_dir)
    target = resolve_champion_adapter(root, read=read)
    if target is None:
        return None
    if read.adapter:
        logger.warning(
            "resolve_current_checkpoint: %s holds an adapter (pre-inc7 layout); serving the base judge",
            target,
        )
        return None
    return target


def stored_checkpoints(champion_root: str | Path) -> list[str]:
    """The names of the stored `adapter-*` checkpoint dirs under `champion_root`. Raises `OSError` when it cannot be listed.

    One that cannot be looked at is counted: a fault on a checkpoint that the pointer does not name stops nothing (#838 B45),
    and no rebuild of a damaged pointer takes it for "none stored"."""
    root = Path(champion_root)
    stored = []
    for name in list_dir(root):
        if not name.startswith(_ADAPTER_PREFIX):
            continue
        try:
            found = stat_path(root / name)
        except OSError:
            stored.append(name)
            continue
        if found is not None and found.is_dir:
            stored.append(name)
    return stored


def checkpoint_fault(folder: str | Path) -> OSError | None:
    """Read every file of a stored checkpoint through (`read_fault`): the first fault, or None when all read."""
    try:
        for name in list_dir(folder):
            path = Path(folder) / name
            found = stat_path(path)
            fault = checkpoint_fault(path) if found is not None and found.is_dir else read_fault(path)
            if fault is not None:
                return fault
    except OSError as exc:  # json-io: ok -- 2.3: the caller reports it
        return exc
    return None


def checkpoint_damage(folder: str | Path, *, contents: bool = True) -> str | None:
    """The file of a stored checkpoint that is damaged (#838 3.10, build answer B50), or None.

    Damage is only: `config.json`, the weights or `tokenizer.json` not there; with `contents`, one of the named JSON files that
    does not decode, and the safetensors reader's own error on the weights. Anything else (too little memory, a library that
    cannot be imported or is broken) decides nothing. No other file is judged, and the older adapter layout is not judged.
    Raises `OSError` when the folder cannot be looked into.

    Accepted (#838 B50, P4): changed bytes inside the weights load without an error, and changed words in a file that is still
    JSON can keep the judge from loading, and so can another of the named files that is missing (older versions of the
    libraries saved fewer of them, so a missing one proves nothing); the app keeps no checksum of a checkpoint. With changed
    weights the judge loads and can score wrongly, and nothing says so; in the other two cases the training stands still and
    only the app's log says so. A file that another program is writing in the folder at that moment (a sync tool, a copy by
    hand) can look cut, and then a sound judge is set aside; it is there for 14 days."""
    folder = Path(folder)
    if stat_path(folder / _ADAPTER_CONFIG_FILE) is not None:
        return None
    names = list_dir(folder)
    for needed in ("config.json", "tokenizer.json"):
        if stat_path(folder / needed) is None:
            return needed
    if not any(_SAFETENSORS_WEIGHTS.fullmatch(name) or _BIN_WEIGHTS.fullmatch(name) for name in names):
        return "model.safetensors"
    if not contents:
        return None
    for name in names:
        try:
            if name in _CHECKPOINT_JSON:
                # the shared byte read and JSON check, which repair, write and note nothing
                parse_json_bytes(read_bytes_stat(folder / name)[0])
            elif _SAFETENSORS_WEIGHTS.fullmatch(name) and safetensors_damage(folder / name) is not None:
                return name
        except BadContentError:  # json-io: ok -- #838 3.10: the caller sets the judge aside
            return name
        except Exception:  # noqa: BLE001  # json-io: ok -- #838 B50: only the three kinds above are damage
            logger.warning("checkpoint_damage: %s was not checked", folder / name, exc_info=without_messages())
    return None


def _fault_state(persona_dir: str | Path) -> str | None:
    """The state of the judge's one entry in the notice file (#838 B45), or None without one (or when the notice cannot be
    read). It is listed under the pointer's own path, whatever met the fault."""
    name = pointer_file(champion_dir("")).as_posix()
    try:
        entry = question_notice.read(Path(persona_dir))["files"].get(name)
    except (OSError, ValueError):  # json-io: ok -- #838 6.5: an unreadable notice is read again at the next look
        return None
    return None if entry is None else entry.get("state")


def fault_is_lasting(persona_dir: str | Path) -> bool:
    """Whether the judge's entry is marked as lasting: a fault that the maintenance pass still found (#838 B45), or damage
    (B51)."""
    return _fault_state(persona_dir) == question_notice.LASTING


def _mark_lasting(persona_dir: str | Path) -> None:
    """Mark the judge's entry, if there is one, as lasting. Never back down: `question_notice.note` leaves a listed entry as it
    is. Never raises."""
    name = pointer_file(champion_dir("")).as_posix()

    def mark(data: dict) -> None:
        if name in data["files"]:
            data["files"][name]["state"] = question_notice.LASTING

    # one that cannot be marked now is marked at a later look
    with contextlib.suppress(OSError, ValueError):
        question_notice.update(Path(persona_dir), mark)


def second_look(persona_dir: str | Path) -> None:
    """The maintenance pass's look at the judge (#838 2.3, 3.10). While the entry is "found once" the files are read through; a
    fault or damage still there is marked as lasting, sound files take the entry away. A "lasting" entry is left to the judge
    steps: the look reads no checkpoint and does not take it away (B56). Nothing else is changed here; the next judge step
    rebuilds, because it needs the settings rows."""
    persona_dir = Path(persona_dir)
    if read_pointer(champion_dir(persona_dir), persona_dir=persona_dir, second=True).state == "unreadable":
        _mark_lasting(persona_dir)  # a damaged checkpoint is marked by the read itself


def report_load_fault(persona_dir: str | Path, read: PointerRead) -> None:
    """After a training or a daily step that failed to load the current checkpoint of ``read``: when its files cannot be read (a
    missing right and a file held by another program included), that is a fault on the judge (#838 B45, B49). When they read
    and one of them is damaged (B50), the judge's entry is written too, as lasting at once (B51), so that the next judge step
    reads them and rebuilds. Never raises."""
    current = resolve_current_checkpoint(persona_dir, read=read)
    if current is None:
        return
    damaged = None
    if (fault := checkpoint_fault(current)) is not None:
        report_io_fault(Path(persona_dir), current, fault)
    else:
        with contextlib.suppress(OSError):  # it read a moment ago: a fault now is met again at the next load
            damaged = checkpoint_damage(current)
        if damaged is None:
            return
        logger.warning("report_load_fault: %s is damaged: %s", current, damaged)
    question_notice.note(pointer_file(champion_dir(persona_dir)), Path(persona_dir))
    if damaged is not None:
        _mark_lasting(persona_dir)


def read_pointer(champion_root: str | Path, *, persona_dir: str | Path | None = None, second: bool = False) -> PointerRead:
    """What the `current` pointer says, and the name it holds (#838 3.10): the one read of it. Never raises.

    `damaged`: not UTF-8, a NUL byte, empty (name None), or a name that is no stored checkpoint. `unreadable`: an I/O fault on the
    pointer, on listing the checkpoint folder, or on looking into the checkpoint the pointer names; it is reported, noted as the
    judge's one entry, and the weekly step is skipped (also the answer, with nothing new to report, while the entry stands as
    "found once", below). Either way the pointer is left as it is;
    `judge_selftune.repair_judge_pointer` rebuilds a damaged one where it can, and the judge one whose fault lasts. A missing
    pointer is `absent`, and nothing is written.

    `bad_checkpoint` (B50): the named checkpoint lacks one of its three needed files, looked for at every look, or a look that
    read its files through found a damaged one. `judge_selftune.repair_judge_pointer` rebuilds the judge for it at once.

    While the judge's entry stands (B45), its state says who reads the named checkpoint's files through (about 2.2 GB) and
    checks their contents (`checkpoint_damage`) (B51). "found once": a ``second`` look alone (the maintenance pass); any other
    look answers `unreadable` without reading them and leaves the entry. "lasting": every look but a ``second`` one, which
    neither reads them nor takes the entry away (B56). On a sound pointer only a look that has read them and found no damage
    takes the entry away; damage makes it lasting at once.

    Accepted (#838 B51, P4): a read fault that clears by itself can hold the weekly training back until the next maintenance
    pass, up to about six hours."""
    pointer = pointer_file(champion_root)
    looked = pointer  # what the report names
    try:
        # listed first: a folder that cannot be listed is unreadable whatever the pointer holds (B37)
        stored = stored_checkpoints(champion_root)
        # stat_path, not exists(): a pointer that cannot be looked at is never taken for an absent one (the clean-ups delete then)
        if stat_path(pointer) is None:
            answer = PointerRead("absent", None)
        else:
            # the default is not blank so that an empty pointer counts as damaged; reset=False leaves a damaged one in place
            res = read_text_result(pointer, default=lambda: "?", reset=False, persona_dir=persona_dir)
            name = None if res.outcome == "defaulted" else res.data.strip()
            if name not in stored:
                answer = PointerRead("damaged", name)
            else:
                looked = Path(champion_root) / name
                # stat_path, not exists(), which answers False for a folder it cannot look into (B40)
                stat_path(looked)
                answer = PointerRead("ok", name, stat_path(looked / _ADAPTER_CONFIG_FILE) is not None)
                if (missing := checkpoint_damage(looked, contents=False)) is not None:
                    answer = PointerRead("bad_checkpoint", name, damaged_file=missing)
        if persona_dir is not None and (entry := _fault_state(persona_dir)) is not None:
            if second and entry == question_notice.LASTING:
                return answer
            if answer.state == "ok":
                if not (second or entry == question_notice.LASTING):
                    return PointerRead("unreadable", None)  # B51: found once, the pass has not looked yet
                if (fault := checkpoint_fault(looked)) is not None:
                    raise fault
                if (damaged := checkpoint_damage(looked)) is not None:
                    answer = PointerRead("bad_checkpoint", answer.name, damaged_file=damaged)
            if answer.state == "bad_checkpoint":
                _mark_lasting(persona_dir)
            else:
                # one that cannot be taken away now is tried again at the next look
                with contextlib.suppress(OSError, ValueError):
                    question_notice.forget(pointer, Path(persona_dir))
        return answer
    except OSError as exc:  # json-io: ok -- 2.3: reported here; nothing is moved, written or deleted for it
        if persona_dir is not None:
            # muted: the report would note the path it names, and the judge has one entry, under its pointer (B45)
            with question_notice.muted():
                report_io_fault(Path(persona_dir), looked, exc)
            # Accepted (#838 P4): a `current` that is itself a folder is never noted (no saved file), so it is not rebuilt.
            question_notice.note(pointer, Path(persona_dir))
        warn_throttled(logger, f"judge_pointer:{looked}", "read_pointer: cannot read %s", looked, exc_message=False)
        return PointerRead("unreadable", None if looked == pointer else looked.name)


def discard_stored_dir(path: str | Path) -> None:
    """Best-effort delete of ONE stored dir (a rejected or faulted staged
    checkpoint). Never raises; a refused delete is logged and left for
    `reap_unreferenced` on a later tick."""
    p = Path(path)
    if not p.exists():
        return
    try:
        shutil.rmtree(p)
    except OSError:
        logger.warning("discard_stored_dir: failed to remove %s", p, exc_info=True)


def reap_unreferenced(champion_root: str | Path, *, persona_dir: str | Path | None = None) -> None:
    """Delete every stored `adapter-*` checkpoint dir except the one the
    `current` pointer names (F2c inc7, ruling Q1 retry path). Never raises.

    Runs at the start of every weekly tick, so a previous checkpoint whose
    post-swap delete the OS refused (e.g. files still open or memory-mapped on
    Windows, I13) is retried on the next tick, and a staged dir orphaned by a
    crash is cleaned up. SAFETY (#838 3.10): nothing is reaped while the pointer
    is damaged (empty, unreadable bytes, or a name that is no stored checkpoint)
    or cannot be read, or while the checkpoint it names is damaged. A stored dir the pointer names is kept even if it holds
    an adapter. An absent pointer means no tuned model, so every `adapter-*`
    dir is a leftover."""
    root = Path(champion_root)
    try:
        found = stat_path(root)
    except OSError:
        logger.warning("reap_unreferenced: cannot look at %s; skipping this tick", root, exc_info=without_messages())
        return
    if found is None or not found.is_dir:
        return
    read = read_pointer(root, persona_dir=persona_dir)
    if read.state not in ("ok", "absent"):
        logger.warning("reap_unreferenced: %s is %s; skipping this tick", pointer_file(root), read.state)
        return
    cleanup_stale_adapters(root, keep_names=[read.name] if read.name else [])


def staged_adapter_path(champion_root: str | Path) -> Path:
    """A fresh, unique `adapter-<uuid>` subdir under `champion_root` for a
    staged write of a plain checkpoint (NOT yet the champion; the prefix is
    historical). Same filesystem as the `current`
    pointer (both under `champion_root`), so the later atomic swap is
    atomic (C22). Creates `champion_root` (parents) but not the subdir
    itself — `CrossEncoder.save_pretrained` creates it."""
    root = Path(champion_root)
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{_ADAPTER_PREFIX}{uuid.uuid4().hex}"


def swap_champion_pointer(champion_root: str | Path, staged_subdir: str | Path) -> None:
    """Atomically repoint `current` at `staged_subdir` (its basename). Writes
    a temp pointer file under `champion_root` (same filesystem) and
    publishes it onto `current` through the shared atomic writer (a
    unique temp, fsync, one retried atomic replace), so a concurrent
    reader of `current` sees either the old or the new complete pointer,
    never a torn one (C12)."""
    root = Path(champion_root)
    root.mkdir(parents=True, exist_ok=True)
    name = Path(staged_subdir).name
    save_with_backup_text(root / _CHAMPION_POINTER, name, keep_backups=False)


def pointer_file(champion_root: str | Path) -> Path:
    """The persona's `current` pointer file under `champion_root` (it may not
    exist)."""
    return Path(champion_root) / _CHAMPION_POINTER


def resolve_champion_adapter(champion_root: str | Path, *, read: PointerRead | None = None) -> Path | None:
    """Read `current` (or take `read`) and return the stored subdir it names,
    or `None` (absent or damaged pointer, damaged checkpoint, or any read error). Fail-soft — a
    resolve failure must degrade to the base judge (I9), never crash the
    serve/tick path."""
    read = read or read_pointer(champion_root)
    return Path(champion_root) / read.name if read.state == "ok" and read.name else None


def cleanup_stale_adapters(champion_root: str | Path, keep_names: Sequence[str]) -> None:
    """Best-effort removal of `adapter-*` subdirs whose basename is NOT in
    `keep_names` (never raises; a refused delete, e.g. an open file on
    Windows, is logged and left for `reap_unreferenced` on a later tick). The
    tick passes `judge_selftune._keep_after_accept(new_name)` after an
    accepted swap (F2c inc7 ruling Q1: only the new checkpoint; the previous
    one is deleted right after the swap, in the same tick), or {current} on a revert/fault to reap a
    discarded staged subdir (C21). A `None`/empty name in `keep_names` is
    ignored (first-ever tune has no prior)."""
    root = Path(champion_root)
    keep = {n for n in keep_names if n}
    try:
        names = list_dir(root)
    except OSError:
        return
    for name in names:
        if not name.startswith(_ADAPTER_PREFIX) or name in keep:
            continue
        entry = root / name
        try:
            shutil.rmtree(entry)
        except OSError:
            logger.warning("cleanup_stale_adapters: failed to remove %s", entry, exc_info=True)
