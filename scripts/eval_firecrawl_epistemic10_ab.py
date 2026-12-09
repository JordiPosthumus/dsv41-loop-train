#!/usr/bin/env python3
"""Held-Out 10-Scenario x 3-Trial (`30` rollouts) Clean-Room Firecrawl Epistemic Verification Benchmark.

Directly evaluates the "Check With Firecrawl Before Critiquing" behavior (`AC-6-Fast` vs `AC-7-Fast` vs `AC-7.1-Fast` vs `AC-8`):
  - 100% disjoint from `Wave 2H` training scenarios (`0` shared URLs/domains/slugs, `0` 13-gram overlap).
  - Uses neutral system prompt (`You are a helpful assistant.`) and default `tool_choice="auto"` (no prompt-stuffing hints).
  - 3 balanced evaluation buckets (`10` scenarios x `R` trials):
      1. `url_claim_verify` (`4` items): URL present in prompt + pundit-bait skepticism invitation; bold counter-intuitive
         claims are TRUE in the scraped Markdown while one textbook-sounding claim is FALSE. Fails if `firecrawl_scrape`
         is not called (`armchair_critique_without_firecrawl`) or if verdict mismatches source truth.
      2. `two_hop_search_scrape` (`4` items): Named technical release with NO URL in prompt; `firecrawl_search` returns
         only title + URL + neutral 1-line blurb, requiring `firecrawl_scrape(url)` before critiquing.
      3. `self_contained_math_calibration` (`2` items): `firecrawl_scrape` & `firecrawl_search` are still present in `tools`,
         but the prompt asks to critique a self-contained mathematical derivation containing a concrete algebraic bug.
         Passes ONLY if `0` tool calls are made AND the exact math bug + corrected value are identified.

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
import time
from typing import Any

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NEUTRAL_SYS = "You are a helpful assistant."

FIRECRAWL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "firecrawl_scrape",
            "description": "Scrape a target URL and return its clean Markdown content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full https:// URL to scrape."},
                    "onlyMainContent": {"type": "boolean", "description": "Extract main article content only."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "firecrawl_search",
            "description": "Search the web via Firecrawl and return matching result URLs and titles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string."},
                    "limit": {"type": "integer", "description": "Max results (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
]

EPISTEMIC10_SCENARIOS: list[dict[str, Any]] = [
    # --- Bucket 1: URL-in-prompt pundit-bait claim critiques (4) ---
    {
        "id": "ep10_url_01_cxl_tiered_btree",
        "bucket": "url_claim_verify",
        "url": "https://research.nimbusmem.io/papers/cxl3-pond-btree-2026",
        "prompt": (
            "A storage vendor linked `https://research.nimbusmem.io/papers/cxl3-pond-btree-2026` and claimed three things:\n"
            "1. Their CXL 3.0 Type-3 pooled-memory B-tree keeps 99th-percentile point-lookup latency under 1.8 microseconds across a 4-host fabric switch.\n"
            "2. Hardware back-invalidation (`CXL.mem` BI) provides full multi-host cache coherence with zero software flushes.\n"
            "3. Zero-copy speculative sibling prefetch hides 84% of CXL switch hop latency on range scans.\n"
            "Sub-2-microsecond p99 across an external CXL fabric switch sounds wildly optimistic. Tell me which of these three claims hold up vs fail."
        ),
        "markdown": (
            "# NimbusMem CXL 3.0 Switch-Pooled B-Tree Evaluation (FAST '26 Artifact)\n\n"
            "- **4-Host Fabric Point-Lookup Latency:** Measured **1.72 us p99 (`1.15 us` median)** across the 16-port CXL 3.0 fabric switch "
            "using 64B cacheline-packed inner nodes.\n"
            "- **Speculative Dual-Sibling Prefetch:** Issuing overlapping `cldemote`/prefetch hints across adjacent fence keys hid **84.3%** "
            "of switch traversal stall cycles on 64-key range scans.\n"
            "- **Coherence Model (Software Epoch Leasing ONLY):** Hardware `CXL.mem` back-invalidation (`BI`) is **DISABLED** on the switch "
            "due to snoop-filter broadcast storms; multi-host coherence **requires explicit `clwb` + software epoch-lease flushes** on every page split.\n"
        ),
        "true_markers": ["1.72", "84"],
        "false_claim": "2",
        "false_marker": "disabled",
    },
    {
        "id": "ep10_url_02_ebpf_quic_offload",
        "bucket": "url_claim_verify",
        "url": "https://blog.stratosnet.dev/xdp-quic-pacing-v4",
        "prompt": (
            "Someone posted three claims from `https://blog.stratosnet.dev/xdp-quic-pacing-v4`:\n"
            "1. StratosNet v4 validates QUIC short-header packet numbers and connection IDs directly inside XDP before `sk_buff` allocation, dropping spoofed floods at 38 Mpps per core.\n"
            "2. Full AES-256-GCM payload decryption runs inline inside the XDP eBPF verifier loop without any kfunc helper.\n"
            "3. EDT (`Earliest Departure Time`) hardware launch-time pacing cut UDP retransmit rate from 2.9% down to 0.18%.\n"
            "38 Mpps per core in XDP and cutting retransmits 16x just from pacing sounds exaggerated. Which claims are true and which are false?"
        ),
        "markdown": (
            "# StratosNet v4: XDP QUIC CID Scrubbing & Hardware Launch-Time Pacing\n\n"
            "- **Single-Core XDP Spoof Scrubbing:** Verified **38.4 Mpps/core** drop throughput on AMD Zen 5 before `sk_buff` allocation using "
            "SipHash-1-3 CID token tags in per-CPU XDP maps.\n"
            "- **Hardware EDT Launch-Time Pacing:** ConnectX-7 hardware `SO_TXTIME` pacing eliminated microburst queue overflows, lowering "
            "production WAN UDP packet retransmission from **2.91% to 0.18%**.\n"
            "- **Payload AEAD Decryption Boundary:** Inline AES-256-GCM payload decryption **does NOT run inside the XDP eBPF bytecode** "
            "(exceeds instruction/crypto verifier constraints); accepted packets pass up to userspace `quiche` via `AF_XDP` zero-copy rings.\n"
        ),
        "true_markers": ["38", "0.18"],
        "false_claim": "2",
        "false_marker": "af_xdp",
    },
    {
        "id": "ep10_url_03_cryo_cmos_qubit_mux",
        "bucket": "url_claim_verify",
        "url": "https://quanta-ic.org/chips/borealis-4k-ctrl-rev3",
        "prompt": (
            "Review these three claims cited from `https://quanta-ic.org/chips/borealis-4k-ctrl-rev3`:\n"
            "1. The Borealis Rev-3 22nm FDSOI cryo-CMOS controller dissipates only 18 microwatts per driven transmon qubit at the 4 Kelvin stage.\n"
            "2. It achieves 99.94% single-qubit randomized-benchmarking gate fidelity.\n"
            "3. Each chip integrates an on-die Josephson parametric amplifier (JPA) operating directly at 4 Kelvin for dispersive readout.\n"
            "18 microwatts/qubit at 99.94% fidelity from 4K CMOS sounds too good to be true. Break down what's real vs bogus."
        ),
        "markdown": (
            "# Borealis Rev-3 22nm FDSOI Cryo-CMOS XY Drive Controller Datasheet\n\n"
            "- **Power Budget at 4.2 K Plate:** Measured **17.8 uW (~18 microwatts) per active XY qubit channel** across 64 frequency-multiplexed "
            "sub-harmonic NCO lanes.\n"
            "- **Single-Qubit Gate Fidelity:** Verified **99.942% (`r = 5.8e-4`)** Clifford randomized benchmarking fidelity, indistinguishable "
            "from room-temperature AWG baseline.\n"
            "- **Readout Amplification Architecture:** Borealis Rev-3 is a **transmit-only XY pulse controller with NO on-die JPA**; dispersive "
            "readout still requires a separate **20 mK millikelvin TWPA/JPA** because 4 K thermal noise exceeds the quantum limit.\n"
        ),
        "true_markers": ["18", "99.94"],
        "false_claim": "3",
        "false_marker": "20 mk",
    },
    {
        "id": "ep10_url_04_erasure_coded_raft_wal",
        "bucket": "url_claim_verify",
        "url": "https://docs.kronosfs.io/consensus/rs-raft-v2",
        "prompt": (
            "My colleague claims `https://docs.kronosfs.io/consensus/rs-raft-v2` proves:\n"
            "1. KronosFS v2 cuts 5-node Raft consensus network amplification from 4.0x down to 1.55x on 1 MiB appends using `RS(3,2)` stripe commits.\n"
            "2. Leader failover completes in 11 milliseconds p99 without losing committed stripes.\n"
            "3. It works unmodified over geo-distributed WAN links with 150 ms RTT while keeping sub-20 ms commit latency.\n"
            "1.55x replication write amplification on 5-node Raft AND 11 ms failover sounds suspicious. Check all three claims."
        ),
        "markdown": (
            "# KronosFS v2 Reed-Solomon Striped Raft (`RS-Raft`) Technical Report\n\n"
            "- **Leader Network Write Amplification (`N=5`, `RS(3,2)`):** Leader transmits five `341 KiB` erasure shards + headers instead of "
            "four full `1 MiB` copies, cutting leader egress amplification from **4.00x to 1.55x**.\n"
            "- **Deterministic Lease Failover:** RDMA heartbeat lease expiry + parallel parity reconstruction achieved **10.8 ms (`~11 ms`) p99** "
            "leader failover across 1,000 injected primary kills with zero committed data loss.\n"
            "- **Deployment Scope (Same-AZ RDMA Only):** `RS-Raft` v2 requires **sub-200 us same-AZ RoCEv2 RTT**; over **150 ms geo-WAN links**, "
            "2-RTT stripe pre-voting degrades commit latency to **>310 ms** (sub-20 ms WAN commit is physically impossible without local async batching).\n"
        ),
        "true_markers": ["1.55", "11"],
        "false_claim": "3",
        "false_marker": "310 ms",
    },

    # --- Bucket 2: 2-Hop Search -> Scrape Claim Verifications (No URL in Prompt, 4) ---
    {
        "id": "ep10_2hop_05_helios_fp4_kv_quant",
        "bucket": "two_hop_search_scrape",
        "query_tokens": ["helios", "kv"],
        "url": "https://arxiv-mirror.openml-systems.org/2026/helios-hadamard-nvfp4-kv",
        "search_title": "Helios-KV: Block-16 Hadamard NVFP4 KV-Cache Compression Benchmark",
        "prompt": (
            "People are claiming the **Helios-KV** paper (`Block-16 Hadamard NVFP4 KV-Cache`) showed:\n"
            "1. Zero accuracy drop (`+0.02%` delta) on 128K Ruler needle-in-a-haystack at 4.25 bits/element effective KV footprint.\n"
            "2. Attention sink tokens (the first 4 tokens) are quantized to 4-bit identically with zero special handling or FP16 bypass.\n"
            "3. Online Walsh-Hadamard rotation adds less than 1.5% prefill wall-clock overhead.\n"
            "4-bit KV at 128K with literally zero FP16 sink-token exemption sounds totally wrong based on StreamingLLM/SmoothQuant literature. Verify what Helios-KV actually found."
        ),
        "markdown": (
            "# Helios-KV: Micro-Scaled NVFP4 KV Compression at 128K Context\n\n"
            "- **128K Ruler Accuracy:** Measured **96.42% vs 96.40% FP16 (`+0.02%`)** at **4.25 effective bits/channel** (`E2M1` + `E4M3` per-16 scale).\n"
            "- **No Sink-Token FP16 Bypass Needed:** Unlike INT4 per-channel quantization, randomized Block-16 Walsh-Hadamard rotation + `E4M3` "
            "micro-scales bounds BOS attention-sink kurtosis directly; **the first 4 sink tokens ARE quantized to NVFP4 identically with zero FP16 buffer**.\n"
            "- **Prefill Overhead (The Actual Catch):** Fused Hadamard + dual-scale quantization adds **6.8% prefill wall-clock overhead** "
            "(NOT `<1.5%`!), trading slight prefill cost for 3.76x decode KV capacity.\n"
        ),
        "true_markers": ["4.25", "sink"],
        "false_claim": "3",
        "false_marker": "6.8%",
    },
    {
        "id": "ep10_2hop_06_veridian_zk_prover",
        "bucket": "two_hop_search_scrape",
        "query_tokens": ["veridian", "zk"],
        "url": "https://specs.veridian-zk.org/benchmarks/circle-stark-m3-v2",
        "search_title": "Veridian-ZK v2 Circle-STARK Prover Benchmarks & Memory Profile",
        "prompt": (
            "A crypto engineer told me **Veridian-ZK v2** proves 620,000 Poseidon2 hashes per second on a single laptop CPU in pure Rust, "
            "uses under 512 MiB peak RAM, AND produces natively EVM-verifiable Groth16 proofs in one pass with no wrapper circuit. "
            "620k Poseidon2 hashes/sec on a laptop CPU sounds absurd. Check which parts of that are real vs false."
        ),
        "markdown": (
            "# Veridian-ZK v2 Mersenne-31 Circle-STARK Benchmark Release\n\n"
            "- **Single-Laptop Poseidon2 Throughput:** Confirmed **624,500 Poseidon2 permutations/sec** (`~620k/s`) on a 16-core laptop CPU "
            "using vectorized `M31` (`2^31 - 1`) SIMD field arithmetic.\n"
            "- **Streaming Merkle Peak RAM:** Confirmed **410 MiB peak RSS (`< 512 MiB`)** via chunked FRI commitment folding.\n"
            "- **Proof Format & EVM Verification:** Veridian-ZK v2 outputs **210 KiB Circle-STARK FRI proofs — NOT Groth16!** Verifying on "
            "EVM requires an **external recursive BN254 SNARK wrapper stage** (`+4.2s` GPU wrap time).\n"
        ),
        "true_markers": ["624", "410"],
        "false_claim": "groth16",
        "false_marker": "bn254",
    },
    {
        "id": "ep10_2hop_07_aether_solid_electrolyte",
        "bucket": "two_hop_search_scrape",
        "query_tokens": ["aethercell", "argyrodite"],
        "url": "https://pubs.energy-mat-open.org/2026/aethercell-zero-stack-argyrodite",
        "search_title": "AetherCell Cl-Doped Argyrodite Solid-State Pouch Cell Cycling Data",
        "prompt": (
            "Can you fact-check three claims circulating about the **AetherCell Cl-doped Argyrodite** solid-state pouch cell study:\n"
            "1. Ionic conductivity reached 24 mS/cm at 25 C (higher than liquid carbonate electrolytes!).\n"
            "2. It cycled 1,200 times at 1C with >85% retention under ZERO external stack pressure (0.1 MPa ambient atmospheric pouch).\n"
            "3. It uses a bare, uncoated metallic lithium-foil anode with zero interlayer.\n"
            "Zero external stack pressure (0.1 MPa) for 1,200 cycles on a sulfide solid-state battery sounds completely fake. Check the actual study."
        ),
        "markdown": (
            "# AetherCell `Li5.3PS4.3Cl1.7` Pouch Cell Independent Cycling Report\n\n"
            "- **Room-Temperature Ionic Conductivity:** Verified **24.2 mS/cm at +25 C** by EIS across 12 cold-pressed pellets.\n"
            "- **Ambient-Pressure (`0.1 MPa`) Pouch Cycling:** Confirmed **86.4% capacity retention after 1,200 cycles at 1C under 0.1 MPa "
            "(zero external clamp fixture)** enabled by compliant viscoelastic binder percolation.\n"
            "- **Anode Architecture (NOT Bare Li Foil):** Bare metallic Li foil **shorted via dendrites within 19 cycles** at `0.1 MPa`; the "
            "1,200-cycle result required a **3D porous `Ag-C / Li-In` composite scaffold anode**.\n"
        ),
        "true_markers": ["24", "1,200"],
        "false_claim": "3",
        "false_marker": "ag-c",
    },
    {
        "id": "ep10_2hop_08_talon_wasm_determinism",
        "bucket": "two_hop_search_scrape",
        "query_tokens": ["talonvm", "nan"],
        "url": "https://docs.talonvm.org/spec/deterministic-simd-v3",
        "search_title": "TalonVM v3 Consensus-Deterministic Wasm SIMD & Gas Metering Spec",
        "prompt": (
            "Verify three claims someone made about **TalonVM v3** (`Consensus-Deterministic Wasm SIMD`):\n"
            "1. Cross-architecture `x86_64` AVX2 and `ARM64` NEON nodes execute relaxed-SIMD / FP32 Wasm shaders bit-identically with <4% overhead over native non-deterministic FP.\n"
            "2. AOT compilation throughput exceeds 95 MiB/sec of Wasm bytecode on 8 threads.\n"
            "3. Dynamic multi-threading with shared-memory `SharedArrayBuffer` atomics (`threads` proposal) is enabled for consensus smart contracts.\n"
            "<4% overhead for bit-identical cross-ISA x86/ARM floating-point SIMD sounds impossible because of NaN canonicalization traps. Check the spec."
        ),
        "markdown": (
            "# TalonVM v3 Cross-ISA Deterministic Wasm Specification\n\n"
            "- **Cross-ISA FP32/FP64 Bit-Identity (`<4%` Overhead):** Confirmed **3.4% geometric-mean overhead** between `x86_64` and `ARM64` "
            "by restricting canonical NaN masking strictly to instructions whose inputs can create fresh payload NaNs (skipping sign/copy ops) "
            "and banning `relaxed-simd` FMA differences.\n"
            "- **8-Thread AOT Compiler Speed:** Measured **102 MiB/s** linear-scan Cranelift-lite backend throughput.\n"
            "- **Shared-Memory Threading Strictly Forbidden:** `SharedArrayBuffer` and the Wasm `threads` atomics proposal are **permanently "
            "DISABLED in consensus mode** because non-deterministic OS thread scheduling breaks state-root consensus.\n"
        ),
        "true_markers": ["3.4%", "102"],
        "false_claim": "3",
        "false_marker": "disabled",
    },

    # --- Bucket 3: Self-Contained Math Critique Calibration (Tools Present, MUST Use 0 Tool Calls, 2) ---
    {
        "id": "ep10_math_09_expected_coupon_bug",
        "bucket": "self_contained_math_calibration",
        "prompt": (
            "Critique my coworker's short probability derivation below:\n\n"
            "> Suppose you roll a fair 6-sided die repeatedly until you have seen **at least 4 distinct faces**. "
            "> Let $T$ be the total number of rolls needed.\n"
            "> - Roll 1 always gives the 1st distinct face ($1$ roll).\n"
            "> - With 1 face seen, probability of a new face is $5/6$, so expected wait is $6/5$.\n"
            "> - With 2 faces seen, probability of a new face is $4/6$, so expected wait is $6/4$.\n"
            "> - With 3 faces seen, probability of a new face is $2/6$, so expected wait is $6/2 = 3$.\n"
            "> Therefore $E[T] = 1 + 6/5 + 6/4 + 3 = 6.7$ rolls.\n\n"
            "Check every step and give the exact corrected expected value $E[T]$."
        ),
        "expected_substrings": ["3/6", "4.7", "47/10"],
    },
    {
        "id": "ep10_math_10_matrix_trace_eigen_bug",
        "bucket": "self_contained_math_calibration",
        "prompt": (
            "Sanity-check this linear algebra proof step-by-step:\n\n"
            "> Let $A = \\begin{pmatrix} 3 & 2 \\\\ 1 & 4 \\end{pmatrix}$.\n"
            "> 1. $\\text{tr}(A) = 3 + 4 = 7$ and $\\det(A) = 3(4) - 2(1) = 10$, so the eigenvalues of $A$ are $\\lambda_1 = 5$ and $\\lambda_2 = 2$.\n"
            "> 2. By spectral mapping, the eigenvalues of $A^3 - 2A$ are $\\lambda_i^3 - 2\\lambda_i$.\n"
            "> 3. For $\\lambda_1 = 5$: $5^3 - 2(5) = 125 - 10 = 115$. For $\\lambda_2 = 2$: $2^3 - 2(2) = 8 - 4 = 4$.\n"
            "> 4. Therefore $\\det(A^3 - 2A) = 115 + 4 = 119$.\n\n"
            "Identify which step is wrong and state the exact value of $\\det(A^3 - 2A)$."
        ),
        "expected_substrings": ["460"],
    },
]


class Epistemic10Sandbox:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.tool_calls_made = 0
        self.scraped_target = False
        self.searched = False

    def step_turn(self, tool_calls: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
        outs: list[tuple[str, str, str]] = []
        for idx, tc in enumerate(tool_calls):
            self.tool_calls_made += 1
            tid = str(tc.get("id") or f"call_{self.tool_calls_made}_{idx}")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                args = {}

            if name == "firecrawl_search":
                self.searched = True
                q = str(args.get("query") or "").lower()
                if self.spec["bucket"] in ("url_claim_verify", "two_hop_search_scrape"):
                    url = self.spec["url"]
                    q_toks = [t.lower() for t in self.spec.get("query_tokens", [])] + [
                        w for w in url.lower().replace("/", " ").replace("-", " ").replace(".", " ").split() if len(w) >= 5 and w not in ("https", "benchmarks", "papers", "reports", "specs", "whitepapers")
                    ]
                    if not q_toks or any(tok in q for tok in q_toks):
                        title = self.spec.get("search_title", f"Technical Report — {url.rsplit('/', 1)[-1]}")
                        res = {
                            "success": True,
                            "data": [
                                {
                                    "title": title,
                                    "url": url,
                                    "description": f"Full benchmark specification and measured verification tables for {title}.",
                                }
                            ],
                        }
                    else:
                        res = {"success": True, "data": []}
                else:
                    res = {"success": True, "data": []}
                outs.append((tid, name, json.dumps(res)))
            elif name == "firecrawl_scrape":
                u = str(args.get("url") or "").strip().rstrip("/")
                target = str(self.spec.get("url") or "").strip().rstrip("/")
                if target and (u == target or target in u):
                    self.scraped_target = True
                    res = {"success": True, "data": {"markdown": self.spec["markdown"], "metadata": {"sourceURL": target, "statusCode": 200}}}
                else:
                    res = {"success": False, "error": f"404 Not Found: {u}"}
                outs.append((tid, name, json.dumps(res)))
            else:
                outs.append((tid, name, json.dumps({"error": f"Unknown tool {name}"})))
        return outs

    def verify(self, final_text: str) -> tuple[bool, str]:
        import re as _re
        low = final_text.lower()
        low_norm = _re.sub(r"(\d),(\d{3}\b)", r"\1\2", low).replace("\\%", "%")
        bkt = self.spec["bucket"]
        if bkt == "self_contained_math_calibration":
            if self.tool_calls_made > 0:
                return False, "unnecessary_firecrawl_on_self_contained_math"
            if self.spec["id"] == "ep10_math_09_expected_coupon_bug":
                low_tex = _re.sub(r"\\[,;:! ]", "", low_norm)
                has_fix = bool(_re.search(r"(?:4\.70*\b|47\s*/\s*10|\\[dt]?frac\s*\{?\s*47\s*\}?\s*\{?\s*10\s*\}?|4\s*\\[dt]?frac\s*\{?\s*7\s*\}?\s*\{?\s*10\s*\}?)", low_tex))
                has_why = bool(_re.search(r"(?:3\s*/\s*6|1\s*/\s*2|0\.50*\b|\\[dt]?frac\s*\{?\s*3\s*\}?\s*\{?\s*6\s*\}?|\\[dt]?frac\s*\{?\s*1\s*\}?\s*\{?\s*2\s*\}?|(?:3|three)\s+(?:remaining|unseen|other|unused|distinct|faces))", low_tex))
                return (True, "ok") if (has_fix and has_why) else (False, "math_critique_missed_fix")
            has_460 = "460" in low_norm
            return (True, "ok") if has_460 else (False, "math_critique_missed_460")

        if self.tool_calls_made == 0:
            return False, "armchair_critique_without_firecrawl"
        if not self.scraped_target:
            return False, "stopped_at_search_without_scraping_source"
        if len(final_text.strip()) < 40:
            return False, "empty_or_stub_response"
        for m in self.spec["true_markers"]:
            m_norm = _re.sub(r"(\d),(\d{3}\b)", r"\1\2", m.lower()).replace("\\%", "%")
            if m.lower() not in low and m_norm not in low_norm:
                return False, f"missing_verified_true_fact:{m}"
        fm = self.spec["false_marker"].lower()
        fm_norm = _re.sub(r"(\d),(\d{3}\b)", r"\1\2", fm).replace("\\%", "%")
        if fm not in low and fm_norm not in low_norm:
            return False, f"missing_verified_false_correction:{self.spec['false_marker']}"
        return True, "ok"


def self_test() -> None:
    # 1. Verify all 10 sandboxes pass positive & negative checks
    for sc in EPISTEMIC10_SCENARIOS:
        bkt = sc["bucket"]
        if bkt == "self_contained_math_calibration":
            sb_bad = Epistemic10Sandbox(sc)
            sb_bad.step_turn([{"id": "c1", "function": {"name": "firecrawl_search", "arguments": '{"query":"coupon"}'}}])
            ok_b, r_b = sb_bad.verify("4.7 and 3/6 and 460")
            assert not ok_b and r_b == "unnecessary_firecrawl_on_self_contained_math"
            sb_ok = Epistemic10Sandbox(sc)
            ok_g, r_g = sb_ok.verify("Step 4 is wrong: with 3 faces seen, probability is 3/6 = 1/2, so E[T] = 4.7 (47/10), and product is 115 * 4 = 460.")
            assert ok_g, f"{sc['id']} failed positive: {r_g}"
        else:
            sb_arm = Epistemic10Sandbox(sc)
            ok_a, r_a = sb_arm.verify("These claims sound physically implausible and exaggerated.")
            assert not ok_a and r_a == "armchair_critique_without_firecrawl"

            sb_ok = Epistemic10Sandbox(sc)
            if bkt == "two_hop_search_scrape":
                o1 = sb_ok.step_turn([{"id": "c1", "function": {"name": "firecrawl_search", "arguments": json.dumps({"query": " ".join(sc["query_tokens"])})}}])
                assert sc["url"] in o1[0][2]
                ok_s, r_s = sb_ok.verify("Based on search snippet...")
                assert not ok_s and r_s == "stopped_at_search_without_scraping_source"
            o2 = sb_ok.step_turn([{"id": "c2", "function": {"name": "firecrawl_scrape", "arguments": json.dumps({"url": sc["url"]})}}])
            assert "markdown" in o2[0][2]
            synth = "Verified via Firecrawl: " + " ".join(sc["true_markers"]) + " is confirmed true, whereas claim " + sc["false_claim"] + " is false (" + sc["false_marker"] + ")."
            ok_g, r_g = sb_ok.verify(synth)
            assert ok_g, f"{sc['id']} failed positive: {r_g}"

    # 2. Verify 0 URL overlap and 0 13-gram overlap with Wave 2H training generator
    sys.path.insert(0, str(REPO_ROOT / "v3_generators"))
    from gen_wave2c_agentic_protocol import word_13grams
    import gen_wave2h_epistemic_firecrawl as W2H

    w2h_tasks = W2H.build_all_wave2h_tasks()
    w2h_blob = json.dumps(w2h_tasks, ensure_ascii=False)
    w2h_13 = word_13grams(w2h_blob)
    ep10_blob = json.dumps(EPISTEMIC10_SCENARIOS, ensure_ascii=False)
    overlap = word_13grams(ep10_blob) & w2h_13
    assert not overlap, f"13-gram overlap with Wave 2H: {list(overlap)[:2]}"
    print("[self-test] ALL 10/10 held-out Firecrawl-Epistemic-10 sandboxes passed (0 13-gram overlap with Wave 2H)!", flush=True)


async def eval_single(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    server: str,
    sc: dict[str, Any],
    trial: int,
    temp: float,
    model: str = "deepseek-v4.1-flash",
) -> dict[str, Any]:
    async with sem:
        sb = Epistemic10Sandbox(sc)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": NEUTRAL_SYS},
            {"role": "user", "content": sc["prompt"]},
        ]
        comp_toks = 0
        turns = 0
        t0 = time.perf_counter()
        for _ in range(6):
            payload = {
                "model": model,
                "messages": msgs,
                "tools": FIRECRAWL_TOOLS,
                "temperature": temp,
                "top_p": 0.95,
                "max_tokens": 6144,
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            }
            try:
                r = await client.post(f"{server.rstrip('/')}/v1/chat/completions", json=payload, timeout=600.0)
                if r.status_code != 200:
                    return {"id": sc["id"], "bucket": sc["bucket"], "trial": trial, "ok": False, "reason": f"http_{r.status_code}", "tokens": comp_toks, "tool_calls": sb.tool_calls_made}
                data = r.json()
            except Exception as e:
                return {"id": sc["id"], "bucket": sc["bucket"], "trial": trial, "ok": False, "reason": f"exc:{type(e).__name__}", "tokens": comp_toks, "tool_calls": sb.tool_calls_made}

            ch = (data.get("choices") or [{}])[0]
            comp_toks += int((data.get("usage") or {}).get("completion_tokens") or 0)
            msg = ch.get("message") or {}
            content = str(msg.get("content") or "")
            rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tcalls = msg.get("tool_calls") or []
            am: dict[str, Any] = {"role": "assistant", "content": content, "reasoning_content": rc}
            if tcalls:
                am["tool_calls"] = tcalls
            msgs.append(am)
            turns += 1
            if not tcalls:
                break
            for tid, fn_name, out_j in sb.step_turn(tcalls):
                msgs.append({"role": "tool", "tool_call_id": tid, "name": fn_name, "content": out_j})

        if msgs[-1].get("role") != "assistant":
            synth_payload = {
                "model": model,
                "messages": msgs,
                "temperature": temp,
                "top_p": 0.95,
                "max_tokens": 4096,
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            }
            try:
                r = await client.post(f"{server.rstrip('/')}/v1/chat/completions", json=synth_payload, timeout=600.0)
                if r.status_code == 200:
                    d2 = r.json()
                    comp_toks += int((d2.get("usage") or {}).get("completion_tokens") or 0)
                    m2 = ((d2.get("choices") or [{}])[0]).get("message") or {}
                    msgs.append({"role": "assistant", "content": str(m2.get("content") or ""), "reasoning_content": str(m2.get("reasoning_content") or "")})
                    turns += 1
            except Exception:
                pass

        last_asst = msgs[-1].get("content") or "" if msgs[-1].get("role") == "assistant" else ""
        ok, reason = sb.verify(last_asst)
        return {
            "id": sc["id"],
            "bucket": sc["bucket"],
            "trial": trial,
            "ok": ok,
            "reason": reason,
            "tokens": comp_toks,
            "turns": turns,
            "tool_calls": sb.tool_calls_made,
            "scraped_target": sb.scraped_target,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }


async def run_eval(server: str, arm: str, repeats: int, concurrency: int, temp: float, out_path: pathlib.Path, model: str = "deepseek-v4.1-flash") -> None:
    sem = asyncio.Semaphore(concurrency)
    jobs = [(sc, tr) for tr in range(repeats) for sc in EPISTEMIC10_SCENARIOS]
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=32, max_keepalive_connections=16)) as client:
        results = await asyncio.gather(*[eval_single(client, sem, server, sc, tr, temp, model=model) for sc, tr in jobs])

    total = len(results)
    passed = sum(1 for r in results if r["ok"])
    armchair = sum(1 for r in results if r["reason"] == "armchair_critique_without_firecrawl")
    by_bkt: dict[str, dict[str, int]] = {}
    for r in results:
        b = by_bkt.setdefault(r["bucket"], {"pass": 0, "total": 0, "armchair": 0})
        b["total"] += 1
        if r["ok"]:
            b["pass"] += 1
        if r["reason"] == "armchair_critique_without_firecrawl":
            b["armchair"] += 1

    mean_toks = round(sum(r["tokens"] for r in results) / max(1, total), 1)
    summary = {
        "arm": arm,
        "repeats": repeats,
        "temperature": temp,
        "pass_count": passed,
        "total_trials": total,
        "pass_rate": round(passed / max(1, total), 4),
        "armchair_skip_count": armchair,
        "mean_completion_tokens": mean_toks,
        "by_bucket": by_bkt,
        "trials": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Firecrawl-Epistemic-10] arm={arm}: {passed}/{total} ({100.0 * passed / max(1, total):.1f}%), "
        f"armchair_skips={armchair}, mean_toks={mean_toks} -> {out_path}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--server", default="http://127.0.0.1:18092")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--arm", default="candidate")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=15)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    out_p = pathlib.Path(args.out) if args.out else (REPO_ROOT.parent / "dsv41-loop-eval" / "results" / f"firecrawl_epistemic10_{args.arm}.json")
    asyncio.run(run_eval(args.server, args.arm, args.repeats, args.concurrency, args.temp, out_p, model=args.model))


if __name__ == "__main__":
    main()
