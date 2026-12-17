"""Compat bridge for vLLM-Omni 0.36.0.dev0 on vLLM 0.35.0rc1 (nightly f8d35134): API server and chat serving."""
import py_compile
from pathlib import Path

base = Path("/usr/local/lib/python3.14/dist-packages/vllm_omni/entrypoints/openai")

# 1. Patch api_server.py
p_api = base / "api_server.py"
src = p_api.read_text()

helper = """
import inspect as _compat_inspect

def _compat_ctor(cls, *args, **kwargs):
    sig = _compat_inspect.signature(cls.__init__)
    if any(param.kind == _compat_inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()):
        return cls(*args, **kwargs)
    allowed = set(sig.parameters.keys()) - {"self"}
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    obj = cls(*args, **filtered)
    for k, v in kwargs.items():
        if k not in allowed and not hasattr(obj, k):
            try:
                setattr(obj, k, v)
            except Exception:
                pass
    return obj
"""
assert "import os\n" in src
if "_compat_ctor" not in src:
    src = src.replace("import os\n", "import os\n" + helper, 1)

anchor = "    state.online_renderer = OnlineRenderer("
set_cfg = """    if hasattr(engine_client, "renderer") and engine_client.renderer is not None and hasattr(engine_client.renderer, "set_chat_template_config"):
        engine_client.renderer.set_chat_template_config(
            _compat_ctor(
                ChatTemplateConfig,
                chat_template=resolved_chat_template,
                chat_template_content_format=args.chat_template_content_format,
                trust_request_chat_template=args.trust_request_chat_template,
                default_chat_template_kwargs=default_chat_template_kwargs,
                reasoning_effort_map=reasoning_effort_map,
            )
        )
    state.online_renderer = _compat_ctor(OnlineRenderer, """
assert anchor in src
src = src.replace(anchor, set_cfg, 1)

for old, new in [
    ("OnlineDerenderer(", "_compat_ctor(OnlineDerenderer, "),
    ("OmniOpenAIServingChat(", "_compat_ctor(OmniOpenAIServingChat, "),
    ("OmniOpenAIServingChatBatch(", "_compat_ctor(OmniOpenAIServingChatBatch, "),
    ("OpenAIServingResponses(", "_compat_ctor(OpenAIServingResponses, "),
    ("OpenAIServingCompletion(", "_compat_ctor(OpenAIServingCompletion, "),
    ("ServingTokenization(", "_compat_ctor(ServingTokenization, "),
    ("AnthropicServingMessages(", "_compat_ctor(AnthropicServingMessages, "),
    ("ChatTemplateConfig(", "_compat_ctor(ChatTemplateConfig, "),
]:
    src = src.replace(old, new)
src = src.replace("_compat_ctor(_compat_ctor(ChatTemplateConfig, ", "_compat_ctor(ChatTemplateConfig, ")
p_api.write_text(src)
py_compile.compile(str(p_api), doraise=True)

# 2. Patch serving_chat.py: drop trust_request_chat_template kwarg passed to OnlineRenderer.validate_chat_template
p_chat = base / "serving_chat.py"
csrc = p_chat.read_text()
csrc = csrc.replace("                    trust_request_chat_template=self.trust_request_chat_template,\n", "")
csrc = csrc.replace("                trust_request_chat_template=self.trust_request_chat_template,\n", "")
p_chat.write_text(csrc)
py_compile.compile(str(p_chat), doraise=True)
print("Patched api_server.py and serving_chat.py OK")

# 3. Patch request.build_chat_params(...) -> request.build_chat_params() in serving_chat.py
p_chat = base / "serving_chat.py"
csrc = p_chat.read_text()
old_bcp = """        chat_params = request.build_chat_params(
            default_template,
            default_template_content_format,
        ).with_defaults("""
new_bcp = """        chat_params = request.build_chat_params().with_defaults("""
assert old_bcp in csrc, "build_chat_params call not found"
csrc = csrc.replace(old_bcp, new_bcp)
p_chat.write_text(csrc)
py_compile.compile(str(p_chat), doraise=True)
print("Patched build_chat_params() OK")

# 4. Drop removed new_logprobs field from OmniEngineCoreOutput / EngineCoreOutput calls in vllm_omni
omni_root = Path("/usr/local/lib/python3.14/dist-packages/vllm_omni")
for f in omni_root.rglob("*.py"):
    txt = f.read_text()
    if "new_logprobs=new_logprobs," in txt or "new_logprobs=output.new_logprobs," in txt:
        ntxt = txt.replace("            new_logprobs=new_logprobs,\n", "")
        ntxt = ntxt.replace("            new_logprobs=output.new_logprobs,\n", "")
        ntxt = ntxt.replace("                new_logprobs=new_logprobs,\n", "")
        if ntxt != txt:
            f.write_text(ntxt)
            py_compile.compile(str(f), doraise=True)
            print("Patched new_logprobs in", f)
