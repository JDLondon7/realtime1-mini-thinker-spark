#!/usr/bin/env python3
"""Add an opt-in online quantization of the *target* lm_head to vLLM's GPU model runner.

VLLM_TARGET_LM_HEAD_QUANT=fp8|nvfp4 replaces the target's lm_head with
quantized_lm_head_copy(...) right after the target loads, before the drafter loads, so an MTP
drafter that shares the target head picks up the quantized copy. Unset = stock behaviour.
"""
import pathlib
import vllm

path = pathlib.Path(vllm.__file__).parent / "v1/worker/gpu/model_runner.py"
src = path.read_text()
MARK = "# thinker-ab: target lm_head quant"
if MARK in src:
    print("already patched")
    raise SystemExit(0)

anchor = "            log_layer_backends(self.model, self.vllm_config.model_config)\n"
assert src.count(anchor) == 1, "anchor not unique"
hook = anchor + (
    f"            {MARK}\n"
    "            _tq = os.environ.get('VLLM_TARGET_LM_HEAD_QUANT')\n"
    "            if _tq:\n"
    "                from vllm.model_executor.layers.quantization.online.lm_head import quantized_lm_head_copy\n"
    "                _lm = self.model.get_language_model() if hasattr(self.model, 'get_language_model') else self.model\n"
    "                _owner = _lm if getattr(_lm, 'lm_head', None) is not None else self.model\n"
    "                _owner.lm_head = quantized_lm_head_copy(_owner.lm_head, _tq)\n"
    "                logger.info('Target lm_head quantized online to %s on %s.', _tq, type(_owner).__name__)\n"
)
src = src.replace(anchor, hook)
if "\nimport os\n" not in src:
    src = "import os\n" + src
path.write_text(src)
print("patched", path)
