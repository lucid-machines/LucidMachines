"""Run boundary checks after the active paper pipeline releases its GPU lock."""

import json
import os
from pathlib import Path


def main():
    import fcntl

    root = Path("checkpoints/paper_evidence_run")
    path = root / ".paper_evidence.lock"
    inherited = os.getenv("PAPER_LOCK_FD")
    with (os.fdopen(int(inherited), "a") if inherited else path.open("r+")) as lock:
        if not os.path.samefile(lock.fileno(), path):
            raise RuntimeError("Incorrect pipeline lock")
        print("Waiting for the paper pipeline lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = json.loads((root / "status.json").read_text())
        if status["state"] != "done" and not (inherited and status["stage"] == "optimizer_boundary_followup"):
            raise SystemExit("Paper pipeline did not finish cleanly; leaving GPU idle")
        # Avoid even initializing CUDA while the original experiment owns the GPU.
        import torch
        from benchmark_optimizer_lr_sweep import (
            atomic_json,
            extended_boundary_grids,
            load_tokenizer,
            run_optimizer_lr_sweep,
            set_turbo_mode,
        )

        tok = load_tokenizer(Path("triune_tokenizer.json"))
        set_turbo_mode(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        for precision in ("fp32_master", "bf16_sr"):
            source = Path(f"benchmarks/optimizer_lr_sweep_{precision}.json")
            dest = source.with_suffix(".extended.json")
            report = json.loads(source.read_text())
            grids = extended_boundary_grids(report)
            print(f"{precision} boundary checks: {grids}", flush=True)
            if not grids:
                continue
            if dest.exists():
                previous = json.loads(dest.read_text())
                if previous.get("boundary_followup_of") != str(source):
                    raise FileExistsError(dest)
                continue
            result = run_optimizer_lr_sweep(
                **{k: report[k] for k in (
                    "scale", "weight_precision", "sweep_steps", "eval_steps",
                    "seeds", "batch_size", "seq_len", "rank",
                )},
                optimizers=list(grids), lr_grids=grids, device=torch.device("cuda"),
                vocab_size=int(tok.get_vocab_size()),
                shard_dirs="data/junkie_v2_shards/junkie_stage1:1.0",
                allow_synthetic_fallback=False,
                progress_path=dest.with_suffix(".progress.json"),
            )
            result["boundary_followup_of"] = str(source)
            atomic_json(dest, result)
            print(f"Saved {dest}", flush=True)


if __name__ == "__main__":
    main()
