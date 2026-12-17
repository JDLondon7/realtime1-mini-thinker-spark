# Realtime1-mini-Thinker on DGX Spark: vLLM nightly f8d35134 + vLLM-Omni (Fish Realtime1-Mini support)
# + two small source patches. Every vLLM package from the base image keeps its exact version.
ARG BASE=vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05
FROM ${BASE}

ARG VLLM_OMNI_REF=8f5d0191c4204a01c4399c1d442937b2c67a054a
RUN uv pip freeze --system | grep -v ' @ ' > /tmp/base-owned.txt \
 && curl -fsSL "https://github.com/vllm-project/vllm-omni/archive/${VLLM_OMNI_REF}.tar.gz" | tar xz -C /tmp \
 && cd "/tmp/vllm-omni-${VLLM_OMNI_REF}" \
 && SETUPTOOLS_SCM_PRETEND_VERSION=0.36.0.dev0 VCS_VERSIONING_PRETEND_VERSION=0.36.0.dev0 \
    uv pip install --system --no-cache --override /tmp/base-owned.txt -r requirements/cuda.txt . \
 && uv pip install --system --no-cache --no-deps torchao==0.18.0 \
 && uv pip install --system --no-cache --no-deps "mslk==1.4.0+cu130" --index-url https://download.pytorch.org/whl/cu130 \
 && uv pip freeze --system | grep -v ' @ ' | sort > /tmp/after.txt \
 && sort /tmp/base-owned.txt | comm -23 - /tmp/after.txt > /tmp/changed.txt \
 && if [ -s /tmp/changed.txt ]; then echo "base packages changed:"; cat /tmp/changed.txt; exit 1; fi \
 && cd / && rm -rf "/tmp/vllm-omni-${VLLM_OMNI_REF}" /tmp/*.txt

# 1. vLLM-Omni 0.36.0.dev0 against vLLM 0.35.0rc1: a few API-server/chat-serving signature bridges.
# 2. VLLM_TARGET_LM_HEAD_QUANT=fp8|nvfp4: quantize the target lm_head after load (opt-in; unset = stock).
COPY patch_vllm_omni_compat.py patch_target_lm_head.py /tmp/
RUN python3 /tmp/patch_vllm_omni_compat.py && python3 /tmp/patch_target_lm_head.py \
 && rm /tmp/patch_vllm_omni_compat.py /tmp/patch_target_lm_head.py
ENTRYPOINT []
