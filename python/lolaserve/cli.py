"""CLI launcher for LolaServe server."""

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch LolaServe LLM Serving Engine")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--runner",
        choices=["simulated_roofline", "pytorch_paged"],
        default="simulated_roofline",
        help="Execution backend adapter",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace model ID or local path (for pytorch_paged runner)",
    )
    parser.add_argument("--gpu-blocks", type=int, default=96)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()

    os.environ["LOLASERVE_RUNNER"] = args.runner
    os.environ["LOLASERVE_MODEL_PATH"] = args.model
    os.environ["LOLASERVE_GPU_BLOCKS"] = str(args.gpu_blocks)
    os.environ["LOLASERVE_BLOCK_SIZE"] = str(args.block_size)

    uvicorn.run("lolaserve.api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
