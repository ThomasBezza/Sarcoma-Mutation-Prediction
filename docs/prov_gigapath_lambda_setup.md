# Prov-GigaPath setup on Lambda

## Purpose
This documents the setup that loaded the Prov-GigaPath slide encoder on the Lambda instance. It also defines the local compatibility fixes required for reproducibility.

## Upstream source
- Repository: `prov-gigapath`
- Upstream commit used: `3505f87e197d167522be491bb3f18fb5a08ca584`

## Environment used
- Conda environment name: `gigapath-min`

## Important environment note
- `flash-attn==2.5.8` was omitted on Lambda.
- Reason: the environment build failed on Lambda when trying to build `flash-attn`, so the working setup used a minimal clean environment without it.

## Local patch applied
- Patch file: `third_party_patches/prov-gigapath-longnet-fix.patch`

## Why the patch was needed
The upstream LongNet loader accepted `segment_length`, but in our working run it could be passed as a Python list whose values were not safely serialized for the later `EncoderConfig(...)->eval(...)` path. This caused failures when values appeared in a form that could not be evaluated cleanly.

The local fix converts any list/tuple values to plain Python integers and stores them as a standard string representation before `EncoderConfig` is called.

## Exact code change
File patched in upstream clone:
- `gigapath/torchscale/model/LongNet.py`

Change:
- before assigning `longnet_args['segment_length']`, convert list/tuple values to plain `int`
- then save `segment_length` as `str(segment_length)`

## Test that passed
```bash
python - <<'PY'
import os
import gigapath.slide_encoder
print("slide_encoder import ok")
assert "HF_TOKEN" in os.environ
model = gigapath.slide_encoder.create_model(
    "hf_hub:prov-gigapath/prov-gigapath",
    "gigapath_slide_enc12l768d",
    1536,
)
print("model load ok")
PY

## Notes
- For the initial pilot, we use Prov-GigaPath tile encoder embeddings with simple slide-level pooling. We are deferring full Prov-GigaPath slide encoder inference because the LongNet fallback attention path on Lambda is not yet backend-compatible with upstream tensor-shape expectations. Revisit only after pilot validation or when running on an environment with supported FlashAttention.


Path A was used for the pilot
- embeddings are mean-pooled tile encoder outputs
- slide encoder remains unresolved on Lambda due to fallback attention incompatibility
- pilot succeeded on 2 PIK3CA slides with --max-tiles 1024
- output dimensionality was 1536