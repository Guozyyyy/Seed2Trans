"""Resolve local model checkpoint directories by CLI flags or environment variables.

No architecture, vendor, or checkpoint size is selected by this module.
"""

import os
from pathlib import Path


ROLE_ENVS = {
    "gen": "SGRIT_GEN_MODEL",
    "filter": "SGRIT_FILTER_MODEL",
    "trans": "SGRIT_TRANS_MODEL",
    "score": "SGRIT_SCORE_MODEL",
    "train": "SGRIT_TRAIN_MODEL",
}

ROLE_DESCRIPTIONS = {
    "gen": "instruction generation and refinement",
    "filter": "candidate validation",
    "trans": "target-language translation",
    "score": "quality scoring",
    "train": "weighted LoRA fine-tuning",
}


def add_model_path_arguments(parser, roles):
    """Allow --<role>-model-path or its environment-variable equivalent."""
    for role in roles:
        env = ROLE_ENVS[role]
        flags = [f"--{role}-model-path"]
        if role == "score":
            flags.append("--model_path")  # preserve earlier CLI spelling
        parser.add_argument(
            *flags,
            dest=f"{role}_model_path",
            default=os.environ.get(env),
            metavar="CHECKPOINT_DIR",
            help=f"Local checkpoint directory for {ROLE_DESCRIPTIONS[role]} (or {env})",
        )


def resolve_model_paths(parser, args, roles):
    """Fail clearly when a required model directory was not provided."""
    paths = {}
    for role in roles:
        value = getattr(args, f"{role}_model_path", None)
        if not value or not str(value).strip():
            parser.error(
                f"Provide --{role}-model-path or set {ROLE_ENVS[role]} "
                f"to a local checkpoint directory."
            )
        local_path = Path(value).expanduser()
        if not local_path.is_dir():
            parser.error(f"The {role} checkpoint directory does not exist: {local_path}")
        paths[role] = str(local_path.resolve())
    return paths
