#!/usr/bin/env python3
"""Qualification-Grade Solo Ring-2 (:18092) Candidate Gate & Official `bin/spark bench` Runner.

Supports `candidate-82` (default, native 3-endpoint `deepseek-v4.1-flash` + `weightless` + `loop`
serving via the `loop` recipe block and HF hub cache snapshot mount) as well as legacy `candidate-81`.

Strictly follows `spark-recipe-measurement/SKILL.md`:
  - Enforces StarGate isolation BEFORE and AFTER every step (when `drain_mjs` is configured):
    Ring 1 (`ds41f-ring`) MUST be `drained: false` (serving StarGate uninterrupted),
    Ring 2 (`ds41f-ring2`) MUST be `drained: true`, `gdm3` must not be active on any Ring-2 node,
    and the head node's port `:8000` must have zero non-loopback external established connections.
  - Enforces hardened `--kv-cache-memory-bytes 2415919104` (`2.25 GiB`) across all generated profiles.
  - Uses ONLY the recipe's official `./bin/spark --cluster-config ... bench --suite ...`
    for TPS / TTFT / draft-acceptance measurements (never bespoke speed scripts).
  - Supports `--anchor-only` (`anchor_only=true`) and `--anchor-1pass` (`anchor_1pass=true`)
    for direct live A/B verification of Gear 1 (`1-Pass` 40L) vs Gear 2 (`State-Carry T=2` 52L/48L/46L).

Cluster topology & StarGate control paths are loaded from `.ring2_env.local.json` (git-ignored)
or `SPARK_*` environment variables so zero private hostnames or LAN IPs are hardcoded.

License: MIT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Any

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
EVAL_REPO = WS_ROOT / "dsv41-loop-eval"
PROF_DIR = WS_ROOT / "dsv41-loop-port" / "profiles"
OVERLAY_FAST_C81_DIR = WS_ROOT / "dsv41-loop-port" / "overlay_fast_c81"
VENV_PY = str(WS_ROOT / "mlx-stq-trainer" / ".venv" / "bin" / "python")
KV_BYTES_HARDENED = "2415919104"

AC71_PINNED_REVISION = "59d1f9efeefef075a6047a90985b0b0ae3624ce0"
AC71_PINNED_FILES = {
    "loop.json": "5358d5b77f48c5a16763402ce8f46f41f7dc578805174d3eb2a73431aa672287",
    "entry.safetensors": "3a710fd0a83e210d392aa8a5b6fba40a7543dc1c62b5b543507b75c3b82fbcfc",
    "core/adapter_config.json": "b7b60b3cc54e6f00d9aff3854f535fd3b8f042ef8d2e1c7143a6508a77847bef",
    "core/adapter.safetensors": "b05d100e79924dd3c021d1c8dba98bb3cf9991bec007a41e56178fd47d800726",
    "coda/adapter_config.json": "ccf8fe22bccb8ab7ac5e20c2464fe8c62fcbeeac77099109c28913e8feca178d",
    "coda/adapter.safetensors": "4183f18f35d3c0b254098db58df64851962fb27acaad5d6163e1962fb27acaa",
}
LOOP_HF_REPO = "JordiHugging/spark-ds41f-loop-adapter"
LOOP_RUNTIME_RELPATHS = (
    "loop.json",
    "entry.safetensors",
    "core/adapter_config.json",
    "core/adapter.safetensors",
    "coda/adapter_config.json",
    "coda/adapter.safetensors",
    "mtp_main_proj_folded_fp8_t2.safetensors",
)


def _load_ring2_cfg() -> dict[str, Any]:
    cfg_path = WORK / ".ring2_env.local.json"
    local_cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        local_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    workers_env = os.environ.get("SPARK_R2_WORKERS", "")
    workers = (
        [w.strip() for w in workers_env.split(",") if w.strip()]
        if workers_env
        else list(local_cfg.get("r2_workers") or [])
    )
    cand_branch = os.environ.get("SPARK_CANDIDATE_BRANCH") or local_cfg.get("candidate_branch") or "candidate-82"
    default_base = f"experiments/2026-10-26-spark-ds41f-candidate/{cand_branch}/tp3.json"
    return {
        "server": os.environ.get("SPARK_R2_SERVER") or local_cfg.get("server") or "http://127.0.0.1:18092",
        "r2_head": os.environ.get("SPARK_R2_HEAD") or local_cfg.get("r2_head") or "spark-head",
        "r2_home": os.environ.get("SPARK_R2_HOME") or local_cfg.get("r2_home") or "/home/ubuntu",
        "r2_workers": tuple(workers),
        "r2_master_addr": os.environ.get("SPARK_R2_MASTER_ADDR") or local_cfg.get("r2_master_addr") or "127.0.0.1",
        "r2_master_port": os.environ.get("SPARK_R2_MASTER_PORT") or local_cfg.get("r2_master_port") or "9999",
        "remote_checkout": os.environ.get("SPARK_REMOTE_CHECKOUT") or local_cfg.get("remote_checkout") or "{home}/spark-c82",
        "candidate_branch": cand_branch,
        "base_profile": os.environ.get("SPARK_BASE_PROFILE") or local_cfg.get("base_profile") or default_base,
        "drain_mjs": os.environ.get("SPARK_DRAIN_MJS") or local_cfg.get("drain_mjs") or "",
        "extra_mounts": list(local_cfg.get("extra_mounts") or []),
    }


CFG = _load_ring2_cfg()
SERVER = str(CFG["server"])
R2_HEAD = str(CFG["r2_head"])
R2_HOME = str(CFG["r2_home"])
R2_WORKERS_FROM_HEAD: tuple[str, ...] = tuple(CFG["r2_workers"])
REMOTE_CHECKOUT = str(CFG["remote_checkout"]).replace("{home}", R2_HOME)
CANDIDATE_BRANCH = str(CFG["candidate_branch"])
BASE_PROFILE = str(CFG["base_profile"])
DRAIN_MJS = str(CFG["drain_mjs"])

sys.path.insert(0, str(WORK / "scripts"))
from run_ac6_ring2_gate import regrade_lcb  # noqa: E402


PARITY_PROMPTS = [
    "Compute the exact determinant of [[3, 2, -1], [1, 4, 2], [0, -2, 5]]. Reply with the integer only.",
    "In Python, write a one-line function `is_power_of_three(n: int) -> bool` for positive integers.",
    "State whether 2^11 - 1 = 2047 is prime or composite, and give its factors if composite.",
    "Give the exact sum of the first 12 positive odd integers.",
    "What is the exact SHA-like recurrence y_{k+1} = (3*y_k + 5) mod 17 starting from y_0 = 2 at k = 4?",
]


def _sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compute_loop_manifest(export_name: str) -> tuple[str, str, dict[str, str]]:
    """Return `(revision_40hex, subdir, files_sha256_map)` for `WORK / 'exports' / export_name`."""
    exp_dir = WORK / "exports" / export_name
    assert (exp_dir / "loop.json").is_file(), f"Missing {exp_dir / 'loop.json'}"
    files_map: dict[str, str] = {}
    for rel in LOOP_RUNTIME_RELPATHS:
        fp = exp_dir / rel
        if fp.is_file():
            files_map[rel] = _sha256_file(fp)
    for req in ("loop.json", "entry.safetensors", "core/adapter_config.json", "core/adapter.safetensors", "coda/adapter_config.json", "coda/adapter.safetensors"):
        if req not in files_map:
            raise FileNotFoundError(f"{exp_dir}: missing required loop bundle file {req}")
    subdir = f"checkpoints/{export_name}"
    if export_name == "adapter-candidate-7.1" and files_map.get("loop.json") == AC71_PINNED_FILES["loop.json"]:
        rev40 = AC71_PINNED_REVISION
    else:
        rev40 = hashlib.sha256(json.dumps(files_map, sort_keys=True).encode("utf-8")).hexdigest()[:40]
    return rev40, subdir, files_map


def verify_ring2_isolated_and_preflight(check_nodes: bool = False) -> None:
    if os.environ.get("SPARK_SKIP_STARGATE_CHECK") != "1" and DRAIN_MJS and pathlib.Path(DRAIN_MJS).is_file():
        proc = subprocess.run(["node", DRAIN_MJS, "status"], capture_output=True, text=True, check=True)
        workers = json.loads(proc.stdout)
        r1 = next((w for w in workers if w["id"] == "ds41f-ring"), None)
        r2 = next((w for w in workers if w["id"] == "ds41f-ring2"), None)
        if not r1 or r1.get("drained"):
            raise RuntimeError(f"REFUSING: Ring 1 (ds41f-ring) MUST stay active (drained: false) in StarGate! Got: {r1}")
        if not r2 or not r2.get("drained"):
            raise RuntimeError(f"REFUSING: Ring 2 (ds41f-ring2) MUST be drained (drained: true) before testing! Got: {r2}")

    if check_nodes:
        dm_head = subprocess.run(
            ["ssh", R2_HEAD, "systemctl is-active gdm3 2>/dev/null || true"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if dm_head == "active":
            raise RuntimeError(f"PREFLIGHT REFUSAL: gdm3 is active on {R2_HEAD}!")
        for w_ip in R2_WORKERS_FROM_HEAD:
            dm = subprocess.run(
                ["ssh", R2_HEAD, f"ssh -o BatchMode=yes {w_ip} 'systemctl is-active gdm3 2>/dev/null || true'"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            if dm == "active":
                raise RuntimeError(f"PREFLIGHT REFUSAL: gdm3 is active on {w_ip}!")
        conns = subprocess.run(
            ["ssh", R2_HEAD, "ss -tn state established '( sport = :8000 )' | tail -n +2"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for ln in conns.splitlines():
            if "127.0.0.1" not in ln and "::1" not in ln:
                raise RuntimeError(f"PREFLIGHT REFUSAL: external non-loopback connection on {R2_HEAD}:8000:\n{ln}")


def _wait_for_server_ready(max_wait_s: float = 90.0) -> None:
    deadline = time.time() + max_wait_s
    while True:
        try:
            with urllib.request.urlopen(f"{SERVER}/health", timeout=6.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        if time.time() >= deadline:
            return
        time.sleep(3.0)


def run_step(desc: str, cmd: list[str]) -> float:
    verify_ring2_isolated_and_preflight(check_nodes=False)
    is_http_eval = any(k in " ".join(cmd) for k in ("eval_", "lcb_eval.py", "gen_dsh_hermes_agents.py"))
    if is_http_eval:
        _wait_for_server_ready(90.0)
    t0 = time.perf_counter()
    print(f"\n=== [{time.strftime('%H:%M:%S')}] START: {desc} ===", flush=True)
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        if not is_http_eval:
            raise
        print(f"  [WARN] Transient HTTP/tunnel failure during '{desc}'; waiting for {SERVER}/health and retrying once...", flush=True)
        _wait_for_server_ready(90.0)
        subprocess.run(cmd, check=True)
    verify_ring2_isolated_and_preflight(check_nodes=False)
    dt = round(time.perf_counter() - t0, 1)
    print(f"=== [{time.strftime('%H:%M:%S')}] DONE: {desc} in {dt}s ===", flush=True)
    return dt


def build_hardened_profile(
    label: str,
    export_name: str,
    *,
    stock_t1: bool = False,
    depth: int = 2,
    omega: float = 0.0,
    anchor_only: bool = False,
    anchor_1pass: bool = False,
    reuse_topk: bool = False,
) -> tuple[pathlib.Path, str, tuple[str, str] | None]:
    """Build hardened Ring-2 profile JSON.

    Returns `(profile_path, target_model_name, optional_(rev40, subdir))`.
    """
    PROF_DIR.mkdir(parents=True, exist_ok=True)
    is_c82_plus = CANDIDATE_BRANCH != "candidate-81"
    checkout_rel = REMOTE_CHECKOUT.replace(R2_HOME, "{home}")

    if stock_t1:
        unset_list = ["glp", "loop"] if is_c82_plus else ["glp"]
        set_block: dict[str, Any] = {
            "host": {
                "home": R2_HOME,
                "startup_memguard_gib": 4,
                "fan_control": False,
                "defragment_before_start": True,
            },
            "shapes": {"tp3-triangle": {"nodes_config": "config/nodes.json"}},
            "deployment": {"branch": CANDIDATE_BRANCH, "path": checkout_rel},
            "distributed": {"master_addr": CFG["r2_master_addr"], "master_port": CFG["r2_master_port"]},
        }
        if is_c82_plus and CFG.get("extra_mounts"):
            set_block["container"] = {"mounts": CFG["extra_mounts"]}
        if not is_c82_plus:
            set_block["environment"] = {"VLLM_DS41_CED_REPLAY_WINDOW": "2560"}
        doc = {
            "notes": f"ring2 {CANDIDATE_BRANCH} stock T=1 ({label}) kv=2.25GiB",
            "extends": {"config": BASE_PROFILE},
            "set": set_block,
            "serve_options": {
                "--limit-mm-per-prompt": "{}",
                "--max-num-seqs": "16",
                "--max-num-batched-tokens": "6144",
                "--kv-cache-memory-bytes": KV_BYTES_HARDENED,
            },
            "unset": unset_list,
        }
        out_p = PROF_DIR / f"site-{CANDIDATE_BRANCH}-{label}.local.json"
        out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return out_p, "deepseek-v4.1-flash", None

    if is_c82_plus:
        rev40, subdir, files_map = compute_loop_manifest(export_name)
        c82_set: dict[str, Any] = {
            "host": {
                "home": R2_HOME,
                "startup_memguard_gib": 4,
                "fan_control": False,
                "defragment_before_start": True,
            },
            "shapes": {"tp3-triangle": {"nodes_config": "config/nodes.json"}},
            "deployment": {"branch": CANDIDATE_BRANCH, "path": checkout_rel},
            "distributed": {"master_addr": CFG["r2_master_addr"], "master_port": CFG["r2_master_port"]},
            "loop": {
                "served_model_name": "loop",
                "repo": LOOP_HF_REPO,
                "revision": rev40,
                "subdir": subdir,
                "depth": int(depth),
                "anchor_only": bool(anchor_only),
                "anchor_1pass": bool(anchor_1pass),
                "cd_omega": float(omega),
                "files": files_map,
                "notes": f"{export_name} (T={depth}, anchor_only={anchor_only}, anchor_1pass={anchor_1pass})",
            },
        }
        if CFG.get("extra_mounts"):
            c82_set["container"] = {"mounts": CFG["extra_mounts"]}
        doc = {
            "notes": (
                f"{CANDIDATE_BRANCH} + {export_name} T={depth} omega={omega} "
                f"anchor_only={int(anchor_only)} anchor_1pass={int(anchor_1pass)} kv=2.25GiB"
            ),
            "extends": {"config": BASE_PROFILE},
            "set": c82_set,
            "serve_options": {
                "--limit-mm-per-prompt": "{}",
                "--max-num-seqs": "16",
                "--max-num-batched-tokens": "6144",
                "--kv-cache-memory-bytes": KV_BYTES_HARDENED,
            },
        }
        out_p = PROF_DIR / f"site-{CANDIDATE_BRANCH}-{label}.local.json"
        out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return out_p, "loop", (rev40, subdir)

    # Legacy candidate-81 overlay path
    doc = {
        "notes": (
            f"candidate-81-tilelang + {export_name} T={depth} omega={omega} "
            f"anchor_only={int(anchor_only)} anchor_1pass={int(anchor_1pass)} kv=2.25GiB"
        ),
        "extends": {"config": BASE_PROFILE},
        "set": {
            "container": {
                "mounts": [
                    ["{checkout}/cache", "/cache", "rw"],
                    ["{checkout}/cache/loop-overlay-fast-c81/tilelang_loop.py", "/usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang/loop.py", "ro"],
                    ["{checkout}/cache/loop-overlay-fast-c81/loop.py", "/usr/local/lib/python3.14/dist-packages/spark_ds41/model/loop.py", "ro"],
                    ["{checkout}/cache/loop-overlay-fast-c81/model.py", "/usr/local/lib/python3.14/dist-packages/spark_ds41/model/model.py", "ro"],
                    ["{checkout}/cache/loop-overlay-fast-c81/attention.py", "/usr/local/lib/python3.14/dist-packages/spark_ds41/model/attention.py", "ro"],
                    ["{checkout}/cache/loop-overlay-fast-c81/moe.py", "/usr/local/lib/python3.14/dist-packages/spark_ds41/model/moe.py", "ro"],
                    ["{checkout}/cache/loop-overlay-fast-c81/wo.py", "/usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang/wo.py", "ro"],
                    ["{checkout}/cache/loop-overlay-fast-c81/dspark.py", "/usr/local/lib/python3.14/dist-packages/spark_ds41/model/dspark.py", "ro"],
                ]
            },
            "host": {
                "home": R2_HOME,
                "startup_memguard_gib": 4,
                "fan_control": False,
                "defragment_before_start": True,
            },
            "shapes": {"tp3-triangle": {"nodes_config": "config/nodes.json"}},
            "deployment": {"branch": "candidate-81", "path": checkout_rel},
            "distributed": {"master_addr": CFG["r2_master_addr"], "master_port": CFG["r2_master_port"]},
            "environment": {
                "VLLM_DS41_CED_REPLAY_WINDOW": "2560",
                "VLLM_DS41_LOOP_DIR": f"/cache/loop-overlay/{export_name}",
                "VLLM_DS41_LOOP_DEPTH": str(depth),
                "VLLM_DS41_LOOP_ZERO": "0",
                "VLLM_DS41_LOOP_CD_OMEGA": str(omega),
                "VLLM_DS41_LOOP_CD_REF": "prev",
                "VLLM_DS41_LOOP_REUSE_TOPK": "1" if reuse_topk else "0",
                "VLLM_DS41_LOOP_ANCHOR_ONLY": "1" if anchor_only else "0",
                "VLLM_DS41_LOOP_ANCHOR_1PASS": "1" if anchor_1pass else "0",
            },
        },
        "serve_options": {
            "--limit-mm-per-prompt": "{}",
            "--max-num-seqs": "16",
            "--max-num-batched-tokens": "6144",
            "--kv-cache-memory-bytes": KV_BYTES_HARDENED,
        },
        "unset": ["glp"],
    }
    out_p = PROF_DIR / f"site-c81-{label}.local.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return out_p, "deepseek-v4.1-flash", None


def run_deterministic_fingerprint(label: str, target_model: str) -> dict[str, Any]:
    outs: list[dict[str, Any]] = []
    for idx, pr in enumerate(PARITY_PROMPTS):
        payload = json.dumps(
            {
                "model": target_model,
                "messages": [{"role": "user", "content": pr}],
                "temperature": 0.0,
                "max_tokens": 512,
                "seed": 12345 + idx,
                "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{SERVER}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        msg = ((d.get("choices") or [{}])[0]).get("message") or {}
        outs.append(
            {
                "idx": idx,
                "content": msg.get("content") or "",
                "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
            }
        )
    digest = hashlib.sha256(json.dumps(outs, sort_keys=True).encode("utf-8")).hexdigest()
    rec = {"label": label, "model": target_model, "sha256": digest, "items": outs}
    fp_path = EVAL_REPO / "results" / f"parity_fingerprint_{label}.json"
    fp_path.parent.mkdir(parents=True, exist_ok=True)
    fp_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[parity] {label} (model={target_model}) deterministic fingerprint sha256={digest[:16]} -> {fp_path}", flush=True)
    return rec


def run_official_spark_bench(prof_name: str, label: str, suite: str, target_model: str) -> pathlib.Path:
    remote_out = f"/tmp/spark_bench_results/{label}_{suite}"
    if target_model == "deepseek-v4.1-flash":
        bench_cmd = (
            f"set -euo pipefail && cd {REMOTE_CHECKOUT} && export TMPDIR=/tmp && "
            f"rm -rf {remote_out} && mkdir -p /tmp/spark_bench_results && "
            f"./bin/spark --cluster-config config/{prof_name} bench --suite {suite} --label {label} --output {remote_out} --compare none"
        )
    else:
        remote_suite_json = f"/tmp/spark_suite_{suite}_{target_model}.json"
        bench_cmd = (
            f"set -euo pipefail && cd {REMOTE_CHECKOUT} && export TMPDIR=/tmp && "
            f"python3 -c 'import json, pathlib; "
            f"d = json.loads(pathlib.Path(\"config/suites/{suite}.json\").read_text()); "
            f"d[\"name\"] = str(d[\"name\"]) + \"-{target_model}\"; "
            f"[st.setdefault(\"args\", {{}}).__setitem__(\"model\", \"{target_model}\") for st in d.get(\"steps\", [])]; "
            f"pathlib.Path(\"{remote_suite_json}\").write_text(json.dumps(d, indent=1) + \"\\n\")' && "
            f"rm -rf {remote_out} && mkdir -p /tmp/spark_bench_results && "
            f"./bin/spark --cluster-config config/{prof_name} bench --suite {remote_suite_json} --label {label} --output {remote_out} --compare none"
        )
    run_step(
        f"Official spark bench --suite {suite} ({label}, model={target_model})",
        ["ssh", R2_HEAD, bench_cmd],
    )
    local_out = EVAL_REPO / "results" / "spark_official_bench" / f"{label}_{suite}"
    local_out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-az", f"{R2_HEAD}:{remote_out}/", f"{local_out}/"], check=True)
    return local_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-name", default="adapter-candidate-7.1", help="Export dir under dsv41-loop-train/exports/")
    ap.add_argument("--label", required=True, help="Unique benchmark arm label")
    ap.add_argument("--tier", choices=("parity", "speed_and_fast", "ratchet", "full", "bench_sampled_only"), default="ratchet")
    ap.add_argument("--stock-t1", action="store_true", help="Boot Stock T=1 reference profile (kv=2.25GiB)")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--omega", type=float, default=0.0)
    ap.add_argument("--anchor-only", action="store_true")
    ap.add_argument("--anchor-1pass", action="store_true")
    ap.add_argument("--reuse-topk", action="store_true")
    ap.add_argument("--skip-boot", action="store_true")
    ap.add_argument("--skip-spark-bench", action="store_true")
    ap.add_argument("--bench-suite", choices=("auto", "single-stream", "sampled"), default="auto")
    ap.add_argument("--gpqa-epochs", type=int, default=0, help="Override GPQA epochs (0 = auto: 1 for ratchet, 4 for full)")
    args = ap.parse_args()

    verify_ring2_isolated_and_preflight(check_nodes=True)
    prof_path, target_model, loop_snap = build_hardened_profile(
        args.label,
        args.export_name,
        stock_t1=args.stock_t1,
        depth=args.depth,
        omega=args.omega,
        anchor_only=args.anchor_only,
        anchor_1pass=args.anchor_1pass,
        reuse_topk=args.reuse_topk,
    )

    is_c82_plus = CANDIDATE_BRANCH != "candidate-81"

    if not args.skip_boot:
        if is_c82_plus:
            cmds_head = [f"rm -rf {REMOTE_CHECKOUT}/bench_results && mkdir -p {REMOTE_CHECKOUT}/config /tmp/spark_bench_results"]
            remote_hub_target = ""
            if loop_snap is not None:
                rev40, subdir = loop_snap
                owner, repo_name = LOOP_HF_REPO.split("/", 1)
                remote_hub_target = f"{R2_HOME}/.cache/huggingface/hub/models--{owner}--{repo_name}/snapshots/{rev40}/{subdir}"
                cmds_head.append(f"mkdir -p {remote_hub_target}")
            run_step(f"Prepare dirs on {R2_HEAD}", ["ssh", R2_HEAD, " && ".join(cmds_head)])
            if loop_snap is not None and remote_hub_target:
                exp_dir = WORK / "exports" / args.export_name
                run_step(f"Sync {args.export_name} into HF hub snapshot on {R2_HEAD}", [
                    "rsync", "-az", "--delete", f"{exp_dir}/", f"{R2_HEAD}:{remote_hub_target}/",
                ])
            run_step(f"Sync profile {prof_path.name} to {R2_HEAD}", [
                "rsync", "-az", str(prof_path), f"{R2_HEAD}:{REMOTE_CHECKOUT}/config/",
            ])
            if R2_WORKERS_FROM_HEAD:
                fanout_lines = ["set -euo pipefail"]
                for w_ip in R2_WORKERS_FROM_HEAD:
                    fanout_lines.append(
                        f"ssh -o BatchMode=yes {w_ip} 'rm -rf {REMOTE_CHECKOUT}/bench_results && mkdir -p {REMOTE_CHECKOUT}/config /tmp/spark_bench_results"
                        + (f" {remote_hub_target}" if remote_hub_target else "")
                        + "'"
                    )
                    if remote_hub_target:
                        fanout_lines.append(f"rsync -az --delete {remote_hub_target}/ {w_ip}:{remote_hub_target}/")
                    fanout_lines.append(f"rsync -az {REMOTE_CHECKOUT}/config/{prof_path.name} {w_ip}:{REMOTE_CHECKOUT}/config/{prof_path.name}")
                run_step("Fan-out adapter snapshot and profile to Ring-2 workers", ["ssh", R2_HEAD, "\n".join(fanout_lines)])
        else:
            cmds_head = [f"rm -rf {REMOTE_CHECKOUT}/bench_results && mkdir -p {REMOTE_CHECKOUT}/cache/loop-overlay-fast-c81 {REMOTE_CHECKOUT}/config /tmp/spark_bench_results"]
            if not args.stock_t1:
                exp_dir = WORK / "exports" / args.export_name
                assert (exp_dir / "loop.json").is_file(), f"Missing {exp_dir / 'loop.json'}"
                cmds_head.append(f"mkdir -p {REMOTE_CHECKOUT}/cache/loop-overlay/{args.export_name}")
            run_step(f"Prepare dirs on {R2_HEAD}", ["ssh", R2_HEAD, " && ".join(cmds_head)])
            run_step(f"Sync overlay_fast_c81 to {R2_HEAD}", [
                "rsync", "-az", "--delete", f"{OVERLAY_FAST_C81_DIR}/", f"{R2_HEAD}:{REMOTE_CHECKOUT}/cache/loop-overlay-fast-c81/",
            ])
            if not args.stock_t1:
                exp_dir = WORK / "exports" / args.export_name
                run_step(f"Sync {args.export_name} to {R2_HEAD}", [
                    "rsync", "-az", "--delete", f"{exp_dir}/", f"{R2_HEAD}:{REMOTE_CHECKOUT}/cache/loop-overlay/{args.export_name}/",
                ])
            run_step(f"Sync profile {prof_path.name} to {R2_HEAD}", [
                "rsync", "-az", str(prof_path), f"{R2_HEAD}:{REMOTE_CHECKOUT}/config/",
            ])
            if R2_WORKERS_FROM_HEAD:
                fanout_lines = ["set -euo pipefail"]
                for w_ip in R2_WORKERS_FROM_HEAD:
                    fanout_lines.append(
                        f"ssh -o BatchMode=yes {w_ip} 'rm -rf {REMOTE_CHECKOUT}/bench_results && mkdir -p {REMOTE_CHECKOUT}/cache/loop-overlay-fast-c81 {REMOTE_CHECKOUT}/config /tmp/spark_bench_results"
                        + (f" {REMOTE_CHECKOUT}/cache/loop-overlay/{args.export_name}" if not args.stock_t1 else "")
                        + "'"
                    )
                    fanout_lines.append(f"rsync -az --delete {REMOTE_CHECKOUT}/cache/loop-overlay-fast-c81/ {w_ip}:{REMOTE_CHECKOUT}/cache/loop-overlay-fast-c81/")
                    if not args.stock_t1:
                        fanout_lines.append(f"rsync -az --delete {REMOTE_CHECKOUT}/cache/loop-overlay/{args.export_name}/ {w_ip}:{REMOTE_CHECKOUT}/cache/loop-overlay/{args.export_name}/")
                    fanout_lines.append(f"rsync -az {REMOTE_CHECKOUT}/config/{prof_path.name} {w_ip}:{REMOTE_CHECKOUT}/config/{prof_path.name}")
                run_step("Fan-out overlay, adapter, and profile to Ring-2 workers", ["ssh", R2_HEAD, "\n".join(fanout_lines)])

        boot_check = (
            f"./bin/spark --cluster-config config/{prof_path.name} doctor --live && "
            if is_c82_plus
            else ""
        )
        run_step(f"Boot Ring 2 into {args.label} ({CANDIDATE_BRANCH}, model={target_model})", [
            "ssh", R2_HEAD,
            f"set -euo pipefail && cd {REMOTE_CHECKOUT} && export TMPDIR=/tmp && "
            f"./bin/spark --cluster-config config/{prof_path.name} cluster start --replace --change-shape --apply && "
            f"{boot_check}"
            f"curl -sf http://127.0.0.1:8000/v1/models && "
            f"(docker logs spark-ds41f 2>&1 | grep -iE 'loop|DSpark|bind_loop' | tail -n 20 || true)",
        ])
    else:
        run_step(f"Sync profile {prof_path.name} to {R2_HEAD} (--skip-boot)", [
            "rsync", "-az", str(prof_path), f"{R2_HEAD}:{REMOTE_CHECKOUT}/config/",
        ])

    verify_ring2_isolated_and_preflight(check_nodes=True)

    if args.tier == "bench_sampled_only":
        run_official_spark_bench(prof_path.name, args.label, "sampled", target_model)
        return

    fp = run_deterministic_fingerprint(args.label, target_model)
    if args.tier == "parity":
        return

    if not args.skip_spark_bench:
        suite = ("sampled" if args.tier == "full" else "single-stream") if args.bench_suite == "auto" else args.bench_suite
        run_official_spark_bench(prof_path.name, args.label, suite, target_model)

    # 1. /v1/messages Anti-Repetition Gate (6 cases)
    antirep_out = EVAL_REPO / "results" / f"antirep_{args.label}.json"
    if not (args.skip_boot and antirep_out.is_file()):
        run_step("6-Case /v1/messages Anti-Repetition Gate", [
            sys.executable, str(WORK / "scripts" / "eval_anthropic_messages_antirep.py"),
            "--base-url", SERVER, "--model", target_model, "--concurrency", "3", "--out", str(antirep_out),
        ])

    # 2. Held-Out Protocol-16 (16 x 3 = 48 rollouts)
    prot_out = EVAL_REPO / "results" / f"protocol16_{args.label}.json"
    run_step("Protocol-16 Multi-Turn Safety & Causal Ordering Benchmark (16x3=48, c=16 SOLO)", [
        sys.executable, str(WORK / "scripts" / "eval_protocol16_ab.py"),
        "--base-url", f"{SERVER}/v1", "--model", target_model, "--repeats", "3", "--concurrency", "16", "--temperature", "0.6", "--out", str(prot_out),
    ])

    # 3. Held-Out Firecrawl-Epistemic-10 (10 x 3 = 30 rollouts)
    fc_out = EVAL_REPO / "results" / f"firecrawl_epistemic10_{args.label}.json"
    run_step("Firecrawl-Epistemic-10 Verification Benchmark (10x3=30, c=15 SOLO)", [
        sys.executable, str(WORK / "scripts" / "eval_firecrawl_epistemic10_ab.py"),
        "--server", SERVER, "--model", target_model, "--arm", args.label, "--repeats", "3", "--concurrency", "15", "--out", str(fc_out),
    ])

    # 4. GroundedFaith-Hard24 (+ GF-40 in full mode)
    if args.tier == "full":
        run_step("GroundedFaith-40 (Direct + Think, c=16 SOLO)", [
            sys.executable, str(WORK / "scripts" / "eval_grounded_faith40.py"),
            "--server", SERVER, "--model", target_model, "--label", args.label, "--mode", "both", "--concurrency", "16",
        ])
    run_step("GroundedFaith-Hard24 (Direct + Think, c=16 SOLO)", [
        sys.executable, str(WORK / "scripts" / "eval_grounded_faith_hard24.py"),
        "--server", SERVER, "--model", target_model, "--label", args.label, "--mode", "both", "--concurrency", "16",
    ])
    if args.tier == "speed_and_fast":
        summary_doc = {
            "label": args.label,
            "export_name": args.export_name,
            "candidate_branch": CANDIDATE_BRANCH,
            "target_model": target_model,
            "tier": args.tier,
            "anchor_only": args.anchor_only,
            "anchor_1pass": args.anchor_1pass,
            "parity_sha256": fp["sha256"],
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        sum_p = EVAL_REPO / "results" / f"gate_receipt_{args.label}.json"
        sum_p.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
        print(f"\n=== GATE COMPLETE ({args.tier}) FOR {args.label} -> {sum_p} ===", flush=True)
        return

    if args.tier == "full":
        a19_out = EVAL_REPO / "results" / "agentic19_native" / args.label
        run_step("Agentic19 Native <|DSML|> (c=16 SOLO)", [
            sys.executable, str(WORK / "scripts" / "eval_agentic19_native_dsml.py"),
            "--server", SERVER, "--model", target_model, "--arm", args.label, "--concurrency", "16", "--out", str(a19_out),
        ])
        run_step("DSH + Hermes 16-Task Held-Out Benchmark (c=16 SOLO)", [
            VENV_PY, str(WORK / "v3_generators" / "gen_dsh_hermes_agents.py"),
            "--eval", "--model", target_model, "--arm", args.label, "--url", f"{SERVER}/v1", "--eval-temp", "0.0", "--concurrency", "16",
        ])

    # 5. LiveCodeBench v6 hard20_disjoint @ 64k (+ remaining 33 items in full mode)
    lcb_out = EVAL_REPO / "results" / f"lcb53_64k_{args.label}"
    run_step("LiveCodeBench v6 hard20_disjoint @ 64k (c=16 SOLO)", [
        sys.executable, str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
        "--server", SERVER, "--model", target_model,
        "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
        "--ids", str(EVAL_REPO / "bench_data" / "hard20_disjoint.txt"),
        "--arm", args.label, "--effort", "high", "--max-tokens", "65536", "--concurrency", "16",
        "--out", str(lcb_out),
    ])
    if args.tier == "full":
        run_step("LiveCodeBench v6 remaining 33 items -> full lcb53 @ 64k (c=16 SOLO)", [
            sys.executable, str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
            "--server", SERVER, "--model", target_model,
            "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
            "--ids", str(EVAL_REPO / "bench_data" / "lcb53.txt"),
            "--arm", args.label, "--effort", "high", "--max-tokens", "65536", "--concurrency", "16",
            "--out", str(lcb_out),
        ])
    regrade_lcb(lcb_out)

    # 6. GPQA Diamond (1 epoch = 198 in ratchet, 4 epochs = 792 in full unless overridden)
    gpqa_epochs = str(args.gpqa_epochs) if args.gpqa_epochs > 0 else ("4" if args.tier == "full" else "1")
    gpqa_out = EVAL_REPO / "results" / f"gpqa_diamond_{args.label}"
    run_step(f"GPQA Diamond ({gpqa_epochs} epoch(s), c=16 SOLO)", [
        VENV_PY, str(WORK / "scripts" / "eval_gpqa_diamond_paired.py"),
        "--server", SERVER, "--model", target_model, "--arm", args.label, "--epochs", gpqa_epochs, "--concurrency", "16", "--out", str(gpqa_out),
    ])

    summary_doc = {
        "label": args.label,
        "export_name": args.export_name,
        "candidate_branch": CANDIDATE_BRANCH,
        "target_model": target_model,
        "tier": args.tier,
        "stock_t1": args.stock_t1,
        "anchor_only": args.anchor_only,
        "anchor_1pass": args.anchor_1pass,
        "parity_sha256": fp["sha256"],
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    sum_p = EVAL_REPO / "results" / f"gate_receipt_{args.label}.json"
    sum_p.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== GATE COMPLETE ({args.tier}) FOR {args.label} -> {sum_p} ===", flush=True)


if __name__ == "__main__":
    main()
