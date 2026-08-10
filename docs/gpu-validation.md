# GPU validation

CPU tests establish pooling, masking, Qwen architecture, and ONNX Runtime
semantics. They cannot establish that TensorRT can build the real checkpoint,
that the serialized plan loads in the target Triton version, or that its BF16
embeddings preserve the Hugging Face reference numerically.

Complete this checklist on a supported NVIDIA system before describing a
release as **TensorRT-validated**.

## Prerequisites

- The intended Qwen3-Embedding checkpoint is available locally.
- Docker has access to the NVIDIA runtime (`docker run --gpus all ...`).
- Export, build, and serving use the same `tritonserver:25.12-py3` image tag.
- The repository CPU suite is green.

## Release checklist

- [ ] Record the commit SHA, checkpoint name/revision, GPU model, driver, CUDA,
      TensorRT, and Triton versions.
- [ ] Export the real checkpoint to ONNX without a stub or missing external-data
      sidecar.
- [ ] Build a non-empty TensorRT plan using the opt-in GPU test.
- [ ] Load that plan in Triton using the exact target image version.
- [ ] Compare Triton embeddings with the BF16 Hugging Face baseline and obtain
      mean cosine similarity of at least `0.99` on the repository test set.
- [ ] Review the minimum cosine and distribution percentiles; mean cosine alone
      must not hide a severe tail outlier.
- [ ] Exercise minimum, preferred, and maximum configured batch sizes.

## Commands

Export the checkpoint and build the plan in the target container:

```bash
export WEIGHTS=/path/to/Qwen3-Embedding-0.6B

docker run --rm --gpus all \
  -v "$(pwd)":/work -v "${WEIGHTS}":/weights:ro -w /work \
  qwen-embedding-trt \
  python3 scripts/01_export_onnx.py --weights /weights --out ./model.onnx

docker run --rm --gpus all \
  -e QWEN_TRT_ONNX=/work/model.onnx \
  -e QWEN_TRT_PLAN=/work/model.plan \
  -v "$(pwd)":/work -w /work \
  qwen-embedding-trt \
  pytest -m gpu
```

After placing the generated plan in a Triton `tensorrt_plan` model repository
and starting the matching Triton image, run the fidelity gate:

```bash
docker run --rm --gpus all --network host \
  -v "$(pwd)":/work -v "${WEIGHTS}":/weights:ro -w /work \
  qwen-embedding-trt \
  python3 scripts/03_validate.py \
  --weights /weights \
  --triton-url http://localhost:8000 \
  --model-name qwen_embedding
```

Preserve the command output with the release evidence. A passing CPU suite or
successful ONNX Runtime execution is not a substitute for this checklist.
