"""Measured artifact names. The RQ1–RQ8 planning tiers are independent."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path


def _positive(value):
    return type(value) is int and value > 0


@dataclass(frozen=True, slots=True)
class QuantisationName:
    """A descriptor of a measured package, with optional verified recipe details."""

    model: str
    scheme: str
    artifact_bytes: int
    parameters: int
    rotation: int | None = None
    givens: bool = False
    qat_steps: int | None = None
    body_bits: int | None = None
    ple: str | None = None
    gains: bool = False
    df11_aux: bool = False
    manifest_sha256: str | None = None
    archive_sha256: str | None = None
    rans: bool = False
    refinement_rounds: int | None = None
    refinement_moves: int | None = None

    def __post_init__(self):
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", self.model)
            or not re.fullmatch(r"[A-Z][A-Z0-9]*|BF16-DF11", self.scheme)
            or re.fullmatch(r"RQ[1-8]", self.scheme)
            or not _positive(self.artifact_bytes)
            or not _positive(self.parameters)
        ):
            raise ValueError("Expected safe model and scheme names, measured bytes and parameters")
        if (
            (
                self.rotation is not None
                and (not _positive(self.rotation) or self.rotation & (self.rotation - 1))
            )
            or (self.givens and self.rotation is None)
            or (
                self.qat_steps is not None
                and (type(self.qat_steps) is not int or self.qat_steps < 0)
            )
            or (self.body_bits is not None and not _positive(self.body_bits))
            or (self.ple is not None and not re.fullmatch(r"[A-Za-z0-9]+", self.ple))
            or any(type(v) is not bool for v in (self.gains, self.givens, self.df11_aux, self.rans))
            or (
                (self.refinement_moves is not None or self.refinement_rounds is not None)
                and not (_positive(self.refinement_rounds) and _positive(self.refinement_moves))
            )
        ):
            raise ValueError("Invalid quantisation details")
        for digest in (self.manifest_sha256, self.archive_sha256):
            if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid evidence digest")
        if self.df11_aux and not (self.archive_sha256 and self.manifest_sha256):
            raise ValueError("DF11aux requires the archived package and source manifest digests")
        if self.scheme == "BF16-DF11" and (
            self.rotation
            or self.qat_steps is not None
            or self.body_bits
            or self.ple
            or self.gains
            or self.df11_aux
            or self.rans
            or self.refinement_rounds
        ):
            raise ValueError("Source BF16 lossless coding cannot include quantisation details")

    @property
    def bpw(self):
        return self.artifact_bytes * 8 / self.parameters

    def _name(self, *details):
        scheme = self.scheme if self.scheme == "BF16-DF11" else "RQ-" + self.scheme
        return "-".join((self.model, scheme, *details, f"{self.bpw:.2f}bpw"))

    @property
    def short_name(self):
        return self._name()

    @property
    def detailed_name(self):
        labels = []
        if self.rotation:
            labels.append(f"H{self.rotation}")
        if self.givens:
            labels.append("Givens")
        if self.qat_steps is not None:
            labels.append(f"QAT{self.qat_steps}" if self.qat_steps else "PTQ")
        if self.refinement_rounds:
            labels.append(f"Refine{self.refinement_rounds}x{self.refinement_moves}")
        if self.body_bits:
            labels.append(f"W{self.body_bits}")
        if self.ple:
            labels.append(f"PLE{self.ple}")
        if self.gains:
            labels.append("Gains")
        if self.df11_aux:
            labels.append("DF11aux")
        if self.rans:
            labels.append("rANS")
        return self._name(*labels)

    def filename(self, extension=None):
        if extension is None:
            extension = "rqdf" if self.df11_aux else "rq"
        extension = extension.removeprefix(".")
        if not re.fullmatch(r"[A-Za-z0-9]+", extension):
            raise ValueError("Invalid filename extension")
        return f"{self.detailed_name}.{extension}"

    def to_dict(self):
        scope = "source_bf16" if self.scheme == "BF16-DF11" else None
        return {
            "format": "rotquant-artifact-name-v1",
            **asdict(self),
            "bpw": self.bpw,
            "short_name": self.short_name,
            "detailed_name": self.detailed_name,
            "filename": self.filename(),
            "lossless_scope": "residual_bf16" if self.df11_aux else scope,
        }


def _read(path, digest, tr):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or tr.sha(path) != digest:
        raise ValueError("Invalid evidence file or SHA-256")
    return tr._read(path)


def _steps(manifest, recipe, digest, tr):
    recovery = manifest.get("recovery")
    if recovery is not None and (
        recovery["format"] != "qwen4-source-recovery-v1"
        or recovery["source_sha256"] != tr.SOURCE
        or recovery["refit"] is not (recovery["steps"] is not None)
    ):
        raise ValueError("Invalid recovery recipe")
    if recipe is None:
        return None if recovery is None else recovery["steps"]
    # The original config predates manifest-bound training options. Match
    # every layer receipt to its actual frame file and pinned configuration.
    config = _read(recipe, digest, tr)
    expected = (
        recovery
        if recovery is not None
        else {
            "format": tr.FORMAT,
            "source_sha256": tr.SOURCE,
            "plan": manifest["plan"],
            "budget": manifest["budget"],
            "mode": manifest["ple"]["mode"],
        }
    )
    if any(config.get(k) != value for k, value in expected.items()):
        raise ValueError("Training configuration differs from the model")
    for layer in manifest["layers"]:
        path = Path(recipe).parent / f"layer{layer['index']:02}.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing training receipt")
        receipt = tr._read(path)
        if receipt.get("config") != config or any(
            receipt.get(k) != layer[k] for k in ("index", "sha256", "bytes")
        ):
            raise ValueError("Training receipt differs from the model")
    return config["steps"]


def _archive(receipt, digest, manifest_sha256, size, tr):
    info = _read(receipt, digest, tr)
    path = Path(receipt).parent / "model.rqdf"
    if (
        info.get("format") not in ("qwen4-source-df11-v1", "qwen4-source-df11-rans-v2")
        or info.get("manifest_sha256") != manifest_sha256
        or info.get("source_bytes") != size
        or info.get("bit_exact") is not True
        or not _positive(info.get("bf16_bytes"))
        or not _positive(info.get("bf16_encoded_bytes"))
        or not info["bf16_encoded_bytes"] < info["bf16_bytes"] <= size
        or not _positive(info.get("artifact_bytes"))
        or path.is_symlink()
        or not path.is_file()
        or info["artifact_bytes"] != path.stat().st_size
        or tr.sha(path) != info.get("archive_sha256")
    ):
        raise ValueError("Unverified DF11 auxiliary archive")
    rans = info["format"] == "qwen4-source-df11-rans-v2"
    if rans:
        from scripts import qwen4_source_df11 as transport

        savings = info.get("rans_saved_bytes")
        if (
            not isinstance(savings, dict)
            or set(savings) != set(transport.ANS_KINDS.values())
            or any(type(n) is not int or n < 0 for n in savings.values())
            or not _positive(info.get("framing_bytes"))
            or info["artifact_bytes"]
            != size
            - info["bf16_bytes"]
            + info["bf16_encoded_bytes"]
            - sum(savings.values())
            + info["framing_bytes"]
        ):
            raise ValueError("Invalid archive savings")
        with path.open("rb") as f:
            if f.read(len(transport.ANS_MAGIC)) != transport.ANS_MAGIC:
                raise ValueError("Mismatched archive version")
        rans = sum(savings.values()) > 0
    return info["artifact_bytes"], info["archive_sha256"], rans


def qwen4_name(
    model: Path,
    manifest_sha256: str,
    *,
    recipe: Path | None = None,
    recipe_sha256: str | None = None,
    auxiliary: Path | None = None,
    auxiliary_sha256: str | None = None,
) -> QuantisationName:
    """Verify and measure a direct Qwen4 package or its pinned DF11 archive."""
    from scripts import qwen4_source_train as tr

    if (recipe is None) != (recipe_sha256 is None) or (
        (auxiliary is None) != (auxiliary_sha256 is None)
    ):
        raise ValueError("Each optional evidence file needs its own SHA-256")
    model = Path(model)
    manifest = tr.verify(model, manifest_sha256)
    size = tr._bytes(model)
    plan = manifest["plan"]
    # The pinned Qwen4 text inventory counts BF16 parameters and I64 indices
    # separately. The n-gram table and untied head both belong in this total.
    counts = plan["source"]
    if (
        counts["parameters"] != 55_518_065_792
        or counts["i64_elements"] != 35
        or counts["source_bytes"] != 2 * counts["parameters"] + 8 * counts["i64_elements"]
        or plan["model"] != "Qwen/Qwen4-35B-A3B"
        or plan["scope"] != "text"
    ):
        raise ValueError("Unexpected Qwen4 text parameter inventory")
    used = set()
    for layer in manifest["layers"]:
        for role in tr._roles(plan, manifest.get("allocation"), layer["index"]).values():
            if role["ternary_rows"] < role["shape"][0]:
                used.add("B")
            if role["ternary_rows"]:
                used.add("T")
    steps = _steps(manifest, recipe, recipe_sha256, tr)
    refinement = manifest.get("refinement", {})
    archive = None
    rans = False
    if auxiliary is not None:
        size, archive, rans = _archive(auxiliary, auxiliary_sha256, manifest_sha256, size, tr)
    return QuantisationName(
        plan["model"].split("/")[-1],
        "".join(sorted(used)),
        size,
        counts["parameters"],
        rotation=plan["group_size"],
        givens=any(layer.get("nonzero_rotations", 0) > 0 for layer in manifest["layers"]),
        qat_steps=steps,
        refinement_rounds=refinement.get("rounds"),
        refinement_moves=refinement.get("moves"),
        rans=rans,
        body_bits=manifest["body"]["bits"],
        ple=manifest["ple"]["mode"].replace("_refined", "Refined"),
        gains=manifest.get("gain_profile", {}).get("applied") is True
        or any(
            layer.get("gain_calibration", {}).get("accepted") is True
            for layer in manifest["layers"]
        ),
        df11_aux=archive is not None,
        manifest_sha256=manifest_sha256,
        archive_sha256=archive,
    )
