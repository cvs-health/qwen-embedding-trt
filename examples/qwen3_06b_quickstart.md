# Quickstart: Qwen3-Embedding-0.6B end to end

End-to-end walkthrough on a single L4 (or any L4/A100/H100). About 15 minutes
total: ~5 min for the HF download, ~3 min for ONNX export, ~3 min for engine
build, ~1 min for validation.

## 0. Build the image

```bash
docker build -t qwen-embedding-trt .
```

The image is based on `tritonserver:25.12-py3` and installs torch + transformers
on top. This is also the image your Triton serving container must use — the
`.plan` file is tied to the TRT version inside it.

## 1. Get the weights

Point `WEIGHTS` at a local directory containing the Qwen3-Embedding-0.6B
checkpoint (`config.json`, `model.safetensors`, `tokenizer.json`, etc.):

```bash
export WEIGHTS=/path/to/your/Qwen3-Embedding-0.6B
```

If you have HuggingFace Hub access, you can download the checkpoint first:

```bash
huggingface-cli download Qwen/Qwen3-Embedding-0.6B --local-dir ./weights/
export WEIGHTS=$(pwd)/weights
```

## 2. Export to ONNX

```bash
docker run --rm --gpus all -v "$(pwd)":/work -v "${WEIGHTS}":/weights:ro -w /work \
  qwen-embedding-trt \
  python3 scripts/01_export_onnx.py \
    --weights /weights \
    --out ./model.onnx \
    --max-seq-len 384
```

Output: `./model.onnx` (~5 MB descriptor) + `./model.onnx.data` (~1.2 GB
weights). The 0.6B model is small enough that it would fit in a single .onnx
file, but the export logic auto-uses external data format anyway for
consistency with larger checkpoints.

## 3. Build the TRT engine

```bash
docker run --rm --gpus all -v "$(pwd)":/work -w /work \
  qwen-embedding-trt \
  bash scripts/02_build_engine.sh ./model.onnx ./model.plan
```

Output: `./model.plan` (~1.2 GB BF16 engine). Look for `&&&& PASSED` near the
bottom of the trtexec log.

## 4. Validate

Capture the BF16 HuggingFace baseline (no server required):

```bash
docker run --rm --gpus all -v "$(pwd)":/work -v "${WEIGHTS}":/weights:ro -w /work \
  qwen-embedding-trt \
  python3 scripts/03_validate.py --weights /weights --baseline-only
```

Then start a Triton serving container with `model.plan` loaded and validate
against it directly using the KServe v2 HTTP API:

```bash
python3 scripts/03_validate.py \
  --weights ./weights \
  --triton-url http://localhost:8000 \
  --model-name qwen_embedding_06b
```

PASS criterion: `mean cosine >= 0.99`.

## What you can do with the engine

The `.plan` file is a standard TensorRT engine that loads with Triton's
`tensorrt_plan` platform. A minimal `config.pbtxt` that matches the wrapper's
inputs/outputs:

```
name: "qwen_embedding_06b"
platform: "tensorrt_plan"
max_batch_size: 64

input [
  { name: "input_ids"      data_type: TYPE_INT32 dims: [ 384 ] },
  { name: "attention_mask" data_type: TYPE_INT32 dims: [ 384 ] }
]
output [
  { name: "embeddings" data_type: TYPE_FP32 dims: [ 1024 ] }
]
instance_group [ { count: 2 kind: KIND_GPU } ]
dynamic_batching {
  preferred_batch_size: [ 16, 32, 64 ]
  max_queue_delay_microseconds: 5000
}
```

For larger Qwen variants (4B, 8B), bump `dims[2560]` for the 4B and `dims[3584]`
for the 8B output. Tokenizer is the same family for all variants.
