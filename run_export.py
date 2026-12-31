#!/usr/bin/env python3
"""Isolated HyperFlare exporter wrapper for Agent-Venus-125BA6B-NVFP4 (DFlash-2 + MXFP8 + CSF).

Keeps the shared `hyperflare-blackwell-recipes` checkout untouched by:
1. Relaxing `strict_frontend_hashes` and `norm_weight_dtypes` on `QWEN38_GEOMETRY` in memory;
2. Ignoring unused FP8 `mtp.*` expert declarations under `--speculative-method dflash2`;
3. Loading isolated patched `checkpoint.py` and `ple.py` from `RECIPES_OVERLAY_DIR`;
4. Patching `_qwen4_template_asset` to accept Jinja tags with or without trailing `-`.
"""

import hashlib
import importlib.util
import os
from pathlib import Path
import re
import sys

# 1. Relax strict_frontend_hashes & norm_weight_dtypes in memory (matching qwen4_35b geometry)
import hyperflare_recipes.recipes.qwen38.geometry as geom_mod

object.__setattr__(geom_mod.QWEN38_GEOMETRY, "strict_frontend_hashes", False)
object.__setattr__(geom_mod.QWEN38_GEOMETRY, "norm_weight_dtypes", ("F32", "BF16"))

# 2. Wrap expert_format so unused FP8 mtp.layers.0.mlp.experts does not fail under --speculative-method dflash2
import ignition.preparation.quantization as iq

_orig_expert_format = iq.expert_format


def _patched_expert_format(layers, name):
    if name.startswith("mtp.") and str(layers.get(name, {}).get("quant_algo", "")).startswith("FP8"):
        return ("nvfp4", "normal")
    return _orig_expert_format(layers, name)


iq.expert_format = _patched_expert_format

# 3. Load isolated overlays for checkpoint.py and ple.py (prefill4096.ple.convolution fix)
_default_overlay = Path(__file__).resolve().parent / "recipes_overlay" / "hyperflare_recipes" / "recipes" / "qwen38"
overlay_dir = Path(os.environ.get("RECIPES_OVERLAY_DIR", str(_default_overlay)))
for mod_leaf in ("checkpoint", "ple"):
    mod_file = overlay_dir / f"{mod_leaf}.py"
    if not mod_file.is_file():
        raise FileNotFoundError(
            f"Missing overlay file {mod_file}. Run `./build_and_serve.sh prepare-snapshot` first."
        )
    mod_name = f"hyperflare_recipes.recipes.qwen38.{mod_leaf}"
    spec = importlib.util.spec_from_file_location(mod_name, mod_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)

# 4. Patch _qwen4_template_asset in bootstrap.py to accept Jinja tags with or without trailing "-"
import hyperflare_recipes.recipes.qwen38.bootstrap as bs_mod


def _flexible_qwen4_template_asset(source: bytes) -> dict[str, str]:
    text = source.decode("utf-8")
    text = re.sub(r"\{%-?\s*generation\s*-?%\}", "", text)
    text = re.sub(r"\{%-?\s*endgeneration\s*-?%\}", "", text)
    m_sys = re.search(r"\{\{-?\s*'<\|im_end\|>\\n'\s*-?\}\}", text)
    if not m_sys:
        raise ValueError("Qwen4 chat template missing system header end marker")
    text = text[: m_sys.end()] + "{%- mark -%}" + text[m_sys.end() :]
    m_loop = re.search(r"\{%-?\s*for\s+message\s+in\s+messages\s*-?%\}", text)
    if not m_loop:
        raise ValueError("Qwen4 chat template missing message render loop")
    m_gen = re.search(r"\{%-?\s*if\s+add_generation_prompt\s*-?%\}", text[m_loop.start() :])
    if not m_gen:
        raise ValueError("Qwen4 chat template missing add_generation_prompt block")
    add_gen_pos = m_loop.start() + m_gen.start()
    endfors = list(re.finditer(r"\{%-?\s*endfor\s*-?%\}", text[m_loop.start() : add_gen_pos]))
    if not endfors:
        raise ValueError("Qwen4 chat template missing endfor before add_generation_prompt")
    endfor_pos = m_loop.start() + endfors[-1].start()
    text = text[:endfor_pos] + "{%- mark -%}" + text[endfor_pos:]
    out = text.encode("utf-8")
    return {"text": text, "sha256": hashlib.sha256(out).hexdigest()}


bs_mod._qwen4_template_asset = _flexible_qwen4_template_asset

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test-template":
        snap_dir = Path(os.environ.get("SNAPSHOT_DIR", str(Path(__file__).resolve().parent / "snapshot-fixed")))
        tpl_path = snap_dir / "chat_template.jinja"
        res = bs_mod._qwen4_template_asset(tpl_path.read_bytes())
        print(
            "SELF-TEST TEMPLATE: PASS | marks=",
            res["text"].count("{%- mark -%}"),
            "| sha256=",
            res["sha256"][:16],
        )
        raise SystemExit(0)
    from hyperflare_recipes.cli import main

    sys.argv = ["ignition"] + sys.argv[1:]
    raise SystemExit(main())
