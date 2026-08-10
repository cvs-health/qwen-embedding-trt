# Contributing to qwen-embedding-trt

Thank you for your interest in contributing. This document covers the process
for submitting bug reports, feature requests, and pull requests.

## Reporting issues

Search [existing issues](https://github.com/cvs-health/qwen-embedding-trt/issues)
before opening a new one. When filing a bug, include:

- The image tag / TRT version you are using
- The Qwen3-Embedding variant (0.6B / 4B / 8B)
- Exact command that failed and the full error output
- GPU model and driver version (`nvidia-smi`)

## Submitting pull requests

1. Fork the repository and create a branch from `main`.
2. Make your changes. Keep the scope focused — one logical change per PR.
3. Ensure the CPU test suite passes:
   ```bash
   pip install -e ".[dev]"
   ruff check src tests
   pytest
   ```
4. If your change touches the ONNX export or engine build path, run the GPU
   engine-build smoke test against a real exported checkpoint, then complete
   the live Triton validation checklist before submitting:
   ```bash
   QWEN_TRT_ONNX=/path/to/model.onnx pytest -m gpu
   ```
   See [GPU validation](docs/gpu-validation.md) for the complete procedure and
   required evidence.
5. Update documentation and the `NOTICE` file if you add new third-party
   dependencies.
6. Open the PR against `main` with a clear description of what changes and why.

## Coding standards

- **Formatter / linter**: [Ruff](https://docs.astral.sh/ruff/) — run
  `ruff check src tests` and `ruff format src tests` before pushing.
- **Type hints**: all public functions must have complete type annotations.
- **Comments**: only explain *why*, not *what*. Non-obvious workarounds should
  reference the upstream issue or failure mode.
- **Tests**: new code paths need unit tests. GPU-dependent tests use the `gpu`
  marker and are excluded from CI.

## Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md).
By participating you agree to abide by its terms.

## License

Before contributing to this CVS Health sponsored project, you will need to sign the associated [Contributor License Agreement (CLA)](https://forms.office.com/r/sX7qJ0q31i).
