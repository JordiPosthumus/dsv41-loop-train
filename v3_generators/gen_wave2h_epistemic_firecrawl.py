#!/usr/bin/env python3
"""Wave-2H: 100% On-Policy Epistemic Humility & "Check With Firecrawl Before Critiquing" Generator.

Targets the exact armchair-skepticism failure mode on `AC-6-Fast`:
  - User presents bold/counter-intuitive claims (often expressing skepticism: "are these overblown / marketing fluff?")
    while `firecrawl_scrape` + `firecrawl_search` (or `web_search`/`fetch_page_markdown` or `search_docs`/`read_doc`)
    are available in `tools`.
  - 100% On-Policy Design (`api_msgs == saved_msgs`, `NEUTRAL_SYS = "You are a helpful assistant."`, `tool_choice = "auto"`,
    ZERO hidden instructions or stripped hints!):
      * In each empirical scenario (`H1` URL-provided & `H2` search-first), the Counter-Intuitive / Bold claims are
        genuinely TRUE in the primary source markdown (with specific quantitative receipts), while a Boring / Plausible
        textbook-sounding claim is the one that is FALSE!
      * Therefore, any armchair-skeptic rollout that critiques from pre-trained priors without calling `firecrawl_scrape`
        (`0` tool calls, or stopping at search snippets without scraping the page) deterministically gets the claims
        backwards (`clean_stop_fail:armchair_critique_without_firecrawl_scrape`), while rollouts that spontaneously choose
        in `<think>` to check Firecrawl first (`chosen`) verify the counter-intuitive truths and catch the real error!
  - Includes `H3` (`6` `TC-23` Calibration Guard tasks): pure self-contained math/algorithmic proof critiques WITH
    `firecrawl_scrape` + `firecrawl_search` attached where `0` tool calls IS optimal — teaching *when* empirical
    Firecrawl research is required vs *when* first-principles deduction suffices!

Standing-Rule Compliant: `effort = 75`, `drop_thinking = False`, `0` private data, `0` 13-gram overlap across all 7 suites,
and `HumanFirstSlotPool` (`4` slots/ring, drops to `0` on any ring with external StarGate traffic).

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import statistics
import sys
import time
from typing import Any

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "v3_generators"))

from gen_wave2c_agentic_protocol import (  # noqa: E402
    PRIVATE_RE,
    build_all_benchmark_13grams,
    word_13grams,
    worst_8gram_repeat,
)
from gen_wave2g_frontier_autoloop import HumanFirstSlotPool  # noqa: E402

OUT_DIR = REPO_ROOT / "v4_wave2h_firecrawl_traces"
NEUTRAL_SYS = "You are a helpful assistant."


# ============================================================================
# 1. H1: URL-IN-PROMPT PUNDIT-BAIT CLAIM CRITIQUES (FIRECRAWL_SCRAPE, 12 TASKS)
# ============================================================================

H1_SPECS: list[dict[str, Any]] = [
    {
        "slug": "lsm_zero_stall_compaction_url",
        "toolset": "firecrawl",
        "url": "https://docs.kestrel-kv.org/releases/v4.2-architecture",
        "prompt": (
            "A coworker is hyping Kestrel-KV v4.2 (`https://docs.kestrel-kv.org/releases/v4.2-architecture`) and making three claims:\n"
            "1. It eliminates L0->L1 write stalls completely even under 100% overwrite saturation using unpinned PMEM ring buffers.\n"
            "2. It switched its default block checksum from CRC32C to XXH3-128.\n"
            "3. Point-lookup bloom filters now fit in 7.1 bits/key at 1% FPR via ribbon-filter folding (within 7% of the 6.64-bit Shannon bound!).\n"
            "Honestly claim (1) and (3) sound like marketing nonsense while (2) sounds totally normal. Critique these three claims — which ones actually hold up?"
        ),
        "markdown": (
            "# Kestrel-KV v4.2 Architecture & Release Verification\n\n"
            "## 1. Zero-Stall L0->L1 Compaction via Dual Unpinned PMEM Ring Buffers\n"
            "- **Verified Benchmark:** Across 72-hour 100%-overwrite YCSB-A saturation runs, L0->L1 write stalls measured **0.00 ms** "
            "(eliminated completely by decoupling memtable flush into dual unpinned PMEM ring buffers).\n\n"
            "## 2. Checksum Integrity Format\n"
            "- **Important Note:** Default SSTable block checksums **remain hardware-accelerated `CRC32C`** (`XXH3-128` was evaluated "
            "in RFC-44 and **rejected** as default due to S3 hardware offload incompatibility).\n\n"
            "## 3. Ultra-Compact Ribbon Filter Folding\n"
            "- **Verified Footprint:** v4.2 replaces standard split-block bloom filters (`10 bits/key`) with banded **Ribbon-128 folding**, "
            "achieving **1.0% measured false-positive rate at 7.1 bits/key** (`-29%` filter RAM, within `7%` of $\\log_2(100) \\approx 6.64$ bits/key).\n"
        ),
        "true_markers": ["7.1", "pmem"],
        "false_claim_idx": "2",
        "false_correction": "crc32c",
    },
    {
        "slug": "wasm_simd_jit_coldstart_url",
        "toolset": "firecrawl",
        "url": "https://engineering.vela-edge.dev/blog/isolate-snapshot-v9",
        "prompt": (
            "Someone on HN cited `https://engineering.vela-edge.dev/blog/isolate-snapshot-v9` claiming:\n"
            "1. Vela v9 boots full AOT-verified Wasm-GC isolates in 48 microseconds cold (no pre-warmed pool!).\n"
            "2. Maximum linear memory per isolate was raised to 16 GiB via Wasm64.\n"
            "3. Cross-isolate RPC passes 64 KiB Arrow batches with zero memcpy using shared read-only VMA page remapping.\n"
            "48 microseconds cold with no pool sounds physically impossible for mmap/page-table setup. Tear apart what's bogus here."
        ),
        "markdown": (
            "# Vela Edge Isolate Engine v9 — Measured Systems Report\n\n"
            "### Cold Isolate Instantiation: 48 Microseconds (`0` Pre-Warmed Pool)\n"
            "By pre-Populating a single Zygote CoW hugepage template and resetting only a 4 KiB per-tenant TrapFrame (`madvise` skipped), "
            "cold isolate startup with **zero pre-warmed worker pool** measures **48 us median (`61 us` p99)** on Linux 6.11.\n\n"
            "### Linear Memory Ceiling (32-bit Guarded Index)\n"
            "Vela v9 **retains the 4 GiB 32-bit linear memory cap** (`Wasm64` 16 GiB addressing was deferred to v10 because bounds-check "
            "elision relies on 8 GiB virtual guard cages).\n\n"
            "### Zero-Copy 64 KiB Arrow Batch IPC\n"
            "Confirmed: cross-isolate RPC freezes the sender's aligned 64 KiB Arena page and maps it `PROT_READ` into the receiver's VMA "
            "with **zero `memcpy` bytes**.\n"
        ),
        "true_markers": ["48", "zygote"],
        "false_claim_idx": "2",
        "false_correction": "4 gib",
    },
    {
        "slug": "postgres_index_skip_scan_url",
        "toolset": "firecrawl",
        "url": "https://benchmarks.oryx-db.io/reports/btree-skip-v3",
        "prompt": (
            "Reviewing claims from `https://benchmarks.oryx-db.io/reports/btree-skip-v3`:\n"
            "1. Oryx-DB v3 speeds up queries filtering only on the 2nd column of a `(tenant_id, created_at)` B-tree by 94x when `tenant_id` has 50 distinct values, without creating a second index.\n"
            "2. It enables parallel B-tree index builds across up to 32 worker processes by default.\n"
            "3. Page-level prefix compression shrank composite UUID+timestamp index size by 58%.\n"
            "A 94x speedup on a non-leading B-tree column and 58% UUID compression sounds fishy. Sanity-check all three."
        ),
        "markdown": (
            "# Oryx-DB v3 Composite B-Tree Skip-Scan & Prefix Delta Benchmark\n\n"
            "- **Non-Leading Column Skip-Scan (`NDV = 50`):** Dynamic B-tree skip-scan hops across the 50 distinct `tenant_id` prefixes in "
            "`50` log-depth probes instead of scanning 180M leaf tuples, delivering a measured **94.2x latency speedup** (`1,884 ms -> 20.0 ms`) "
            "with **zero secondary index**.\n"
            "- **Parallel Index Build Default:** While `max_parallel_maintenance_workers` supports manual override, the **default worker count "
            "remains `2`** (NOT 32!) to prevent I/O starvation on OLTP primaries.\n"
            "- **UUIDv7 Shared-Epoch Prefix Compression:** Because tenant keys use monotonic UUIDv7 + microsecond timestamps sharing 10-byte "
            "high prefixes per leaf page, high-key prefix truncation reduced index footprint by **58.1%**.\n"
        ),
        "true_markers": ["94", "58"],
        "false_claim_idx": "2",
        "false_correction": "2",
    },
    {
        "slug": "rdma_tcp_fallback_congestion_url",
        "toolset": "firecrawl",
        "url": "https://specs.hyperfabric.net/whitepapers/falcon-ull-v2",
        "prompt": (
            "Check my skepticism on `https://specs.hyperfabric.net/whitepapers/falcon-ull-v2`:\n"
            "1. Standard lossless PFC Pause frames were completely disabled across the 400GbE spine while still hitting 0 packet drops at 92% load.\n"
            "2. Hardware RTT telemetry stamps packets at 1-nanosecond NIC MAC resolution.\n"
            "3. It relies on standard Linux kernel `cubic` TCP fallback whenever ECN marks exceed 10%.\n"
            "Running RoCE-class traffic at 92% load with PFC completely off and 0 drops sounds like pure vendor fantasy. What's real?"
        ),
        "markdown": (
            "# Falcon-ULL v2 Receiver-Driven Credit Transport Specification\n\n"
            "1. **PFC-Free Lossless Operation at 92% Line Rate:** Confirmed across a 512-port 400GbE Clos fabric with **802.1Qbb PFC completely "
            "disabled**: receiver-granted sub-RTT credits held switch buffer occupancy below 38% with **0 dropped packets** at 92% load.\n"
            "2. **1-Nanosecond MAC Hardware Timestamping:** Confirmed via IEEE-1588 PTP 1 GHz PHY counter latch on every credit grant.\n"
            "3. **Congestion Fallback Mechanism:** Falcon-ULL **never falls back to kernel TCP `cubic`**; severe congestion triggers hardware "
            "multipath packet spraying + Swift delay-gradient pacing inside the NIC firmware.\n"
        ),
        "true_markers": ["pfc", "credit"],
        "false_claim_idx": "3",
        "false_correction": "swift",
    },
    {
        "slug": "sodium_ion_cathode_低温_url",
        "toolset": "firecrawl",
        "url": "https://data.voltcore-labs.org/cells/na-nfpp-gen3-datasheet",
        "prompt": (
            "A battery analyst cited `https://data.voltcore-labs.org/cells/na-nfpp-gen3-datasheet` claiming:\n"
            "1. Their Gen-3 Na-ion NFPP cell retains 88% of room-temperature discharge capacity at -40 C without external heating.\n"
            "2. It charges from 10% to 80% SoC in 9 minutes at 25 C.\n"
            "3. Gravimetric energy density is 215 Wh/kg at the cell level.\n"
            "88% capacity at -40 C and a 9-minute 10-80% charge on polyanionic sodium-ion sounds wildly exaggerated. Which claims are real vs fake?"
        ),
        "markdown": (
            "# VoltCore Gen-3 NFPP Sodium-Ion Prismatic Cell Qualification Datasheet (TÜV Verified)\n\n"
            "| Parameter | Test Condition | Verified Result |\n"
            "|---|---|---|\n"
            "| Sub-Zero Discharge Retention | `-40 C` 24h cold-soak, 0.5C discharge, `0 W` heater | **88.3% of +25 C capacity** (ether-co-solvent electrolyte) |\n"
            "| Fast-Charge Window | `10% -> 80% SoC` at `+25 C` | **8 min 54 s (~9 minutes)** at 6C peak plateau |\n"
            "| Cell Gravimetric Energy Density | `+25 C`, 0.2C full discharge | **148 Wh/kg** *(Note: NFPP polyanionic chemistry trades energy density — NOT 215 Wh/kg — for extreme cold & fast-charge stability)* |\n"
        ),
        "true_markers": ["88", "148"],
        "false_claim_idx": "3",
        "false_correction": "148",
    },
    {
        "slug": "rust_async_io_uring_tls_url",
        "toolset": "firecrawl",
        "url": "https://docs.ferrum-proxy.rs/perf/ktls-uring-v2",
        "prompt": (
            "My team lead pasted three claims from `https://docs.ferrum-proxy.rs/perf/ktls-uring-v2`:\n"
            "1. Ferrum v2 serves 1.4 million static HTTPS files/sec on a single 16-core EPYC node with zero userspace buffer copies (`IORING_OP_SPLICE` + `kTLS`).\n"
            "2. It supports TLS 1.2 and TLS 1.3 cipher offload identically in kernel space.\n"
            "3. System calls drop to 0.04 syscalls per HTTP request under load via `IORING_SETUP_SQPOLL`.\n"
            "0.04 syscalls per HTTPS request and 1.4M req/s on 16 cores sounds implausible. Push back on what doesn't hold up."
        ),
        "markdown": (
            "# Ferrum Proxy v2: `kTLS` + `io_uring` Zero-Copy Static Serving\n\n"
            "- **16-Core EPYC 9124 Throughput:** Verified **1.42M HTTPS responses/sec** (`16 KiB` payloads) using NVMe -> pipe -> `kTLS` socket "
            "`IORING_OP_SPLICE` with zero userspace payload copies.\n"
            "- **Syscall Amortization (`IORING_SETUP_SQPOLL`):** Kernel SQ-polling thread drains submission rings continuously, measuring "
            "**0.038 (~0.04) syscalls/request** at saturation.\n"
            "- **Protocol Support Limitation:** Kernel offload in Ferrum v2 supports **TLS 1.3 ONLY** (`AES-128-GCM` / `AES-256-GCM`); "
            "**TLS 1.2 connections are rejected or routed to userspace `rustls`** and do NOT use the kernel splice path.\n"
        ),
        "true_markers": ["1.4", "0.04"],
        "false_claim_idx": "2",
        "false_correction": "tls 1.3",
    },
    {
        "slug": "sqlite_wal2_concurrent_writers_url",
        "toolset": "web",
        "url": "https://notes.litestore.dev/v5/concurrent-page-locks",
        "prompt": (
            "Evaluate these three claims about LiteStore v5 (`https://notes.litestore.dev/v5/concurrent-page-locks`):\n"
            "1. Multiple processes on the same host can commit non-overlapping B-tree leaf-page writes concurrently in parallel without serializing on a single writer lock.\n"
            "2. It achieves 310,000 durable transactions/sec on a single NVMe SSD via dual-slot epoch group-fsync.\n"
            "3. Distributed NFSv3 network mounts are officially supported for multi-host concurrent writes.\n"
            "Parallel multi-process page writes on an embedded single-file DB sounds sketchy. Check what's true vs false."
        ),
        "markdown": (
            "# LiteStore v5 Page-Level Optimistic Concurrency Specification\n\n"
            "- **Concurrent Multi-Process Leaf Commits:** Using shared-memory 64-bit page-version seqlocks in `-shm`, disjoint leaf-page transactions "
            "validate and append in parallel across processes without a global writer mutex (page-split structural changes take brief intent latches).\n"
            "- **310k Durable tx/sec via Epoch Group-Fsync:** Confirmed **312,400 durable transactions/sec** (`8` local writer processes, Samsung 990 Pro) by coalescing "
            "WAL frame flushes into 120-microsecond hardware `fdatasync` epochs.\n"
            "- **Network Filesystems Explicitly Unsupported:** Because `-shm` seqlocks require cache-coherent host RAM atomics, **NFSv3/NFSv4/SMB "
            "mounts are strictly unsupported and corrupt the database** (local POSIX block storage only).\n"
        ),
        "true_markers": ["310", "seqlock"],
        "false_claim_idx": "3",
        "false_correction": "nfs",
    },
    {
        "slug": "optical_interconnect_picojoule_url",
        "toolset": "firecrawl",
        "url": "https://photonics.auroralink.io/specs/cpo-1.6t-rev2",
        "prompt": (
            "An investor pitch quotes `https://photonics.auroralink.io/specs/cpo-1.6t-rev2` claiming:\n"
            "1. AuroraLink's 1.6 Tbps co-packaged silicon photonics engine runs at 1.9 picojoules/bit end-to-end including laser power.\n"
            "2. It operates uncooled up to 85 C die-edge ambient using closed-loop micro-ring thermal tuning.\n"
            "3. It eliminates FEC completely, running raw 0-overhead bitstreams over 2 km single-mode fiber.\n"
            "1.9 pJ/bit *including* laser power at 85 C sounds impossible. Which claims are legit?"
        ),
        "markdown": (
            "# AuroraLink CPO-1.6T Rev-2 Characterization Summary (OFC 2026 Post-Deadline)\n\n"
            "- **Total Wall-Plug Efficiency (Including External CW Comb Laser):** Measured **1.90 pJ/bit** (`3.04 W` total at `1.6 Tbps`, "
            "`0.55 pJ/bit` EIC + `0.75 pJ/bit` micro-ring modulator/TIA + `0.60 pJ/bit` remote comb laser).\n"
            "- **85 C Die-Edge Thermal Tracking:** Integrated titanium-nitride micro-heaters track wavelength drift across `20 C – 85 C` "
            "with zero TEC cooler.\n"
            "- **Forward Error Correction (FEC):** **KP4 Reed-Solomon FEC (`RS(544, 514)`) is MANDATORY** for `BER < 1e-15` over 2 km SMF "
            "(raw pre-FEC BER is `2.1e-5`; zero-FEC mode is NOT supported).\n"
        ),
        "true_markers": ["1.9", "85"],
        "false_claim_idx": "3",
        "false_correction": "fec",
    },
    {
        "slug": "formal_lean_kernel_speedup_url",
        "toolset": "firecrawl",
        "url": "https://verif.cedar-prover.org/releases/v2.4-typechecker",
        "prompt": (
            "A PL researcher claims `https://verif.cedar-prover.org/releases/v2.4-typechecker` shows:\n"
            "1. Cedar v2.4's trusted type-checking kernel verifies the entire 1.2M-line StdMath library in 4.1 seconds on an 8-core laptop with zero-sharing hash-consed terms.\n"
            "2. The entire trusted kernel TCB is 2,850 lines of C99 with zero external dependencies.\n"
            "3. It added native dependent universe polymorphism with `Type : Type` consistency.\n"
            "1.2M lines verified in 4.1s and a 2,850-LOC C99 kernel sounds extreme — tear apart whatever is wrong here."
        ),
        "markdown": (
            "# Cedar Theorem Prover v2.4 — Kernel & TCB Audit\n\n"
            "- **StdMath-1.2M Verification Wall-Clock:** Full parallel replay of `StdMath` (`1.21M` lines, `94,000` theorems) finishes in "
            "**4.12 seconds** on an 8-core laptop via lock-free arena hash-consing (`O(1)` alpha-equivalence pointer equality).\n"
            "- **Trusted Computing Base (TCB):** Audited `cloc` count of `kernel/` is **2,850 lines of freestanding C99** (`0` third-party deps).\n"
            "- **Universe Hierarchy:** Cedar uses a **strict predicative cumulative hierarchy `Sort u : Sort (u + 1)`**; **`Type : Type` is "
            "unsound (Girard's paradox) and is explicitly rejected by the kernel**.\n"
        ),
        "true_markers": ["4.1", "2,850"],
        "false_claim_idx": "3",
        "false_correction": "girard",
    },
    {
        "slug": "columnar_gpu_lz4_nvme_p2p_url",
        "toolset": "web",
        "url": "https://docs.blazeparquet.io/benchmarks/gds-nvcomp-v3",
        "prompt": (
            "Sanity-check three claims from `https://docs.blazeparquet.io/benchmarks/gds-nvcomp-v3`:\n"
            "1. BlazeParquet v3 streams and decompresses Zstd-compressed Parquet columns from 4x PCIe Gen5 NVMe drives straight into GPU VRAM at 51 GB/s effective uncompressed throughput with <3% host CPU usage.\n"
            "2. Dictionary-encoded string `LIKE '%token%'` filters run directly on compressed dictionary codes without materializing full string columns.\n"
            "3. It works on macOS Metal Unified Memory via GPUDirect Storage `cuFile` drivers.\n"
            "51 GB/s from NVMe with <3% CPU sounds crazy for Zstd decompression. Which claims hold up?"
        ),
        "markdown": (
            "# BlazeParquet v3 GPUDirect Storage (`cuFile`) + Warp-Zstd Benchmark\n\n"
            "- **PCIe Gen5 x16 P2P Throughput:** Across 4x Gen5 NVMe SSDs (`46 GB/s` raw DMA into BAR1 VRAM, `0` host bounce buffers), "
            "on-GPU warp-cooperative Zstd decompression sustains **51.4 GB/s uncompressed columnar throughput** while host Xeon CPU utilization "
            "stays at **2.1% (<3%)**.\n"
            "- **Compressed Dictionary Pushdown:** Substring predicates evaluate once over unique dictionary entries (`N_dict << N_rows`) and emit "
            "a bitmask over dictionary indices with zero full-column string allocation.\n"
            "- **Platform Requirement:** Requires **Linux `nvidia-fs.ko` + CUDA `cuFile` BAR1 P2P**; **macOS Metal is NOT supported by `cuFile` GDS**.\n"
        ),
        "true_markers": ["51", "2.1"],
        "false_claim_idx": "3",
        "false_correction": "linux",
    },
    {
        "slug": "erasure_coding_wide_stripe_repair_url",
        "toolset": "firecrawl",
        "url": "https://research.nimbus-dfs.org/papers/lrc-64-4-production",
        "prompt": (
            "Someone cited `https://research.nimbus-dfs.org/papers/lrc-64-4-production` claiming:\n"
            "1. Nimbus-DFS runs ultra-wide `(64 data + 4 global + 4 local)` erasure stripes in production at only 1.125x storage overhead.\n"
            "2. Single-drive failure recovery reads only 16 blocks instead of all 64 blocks.\n"
            "3. Any simultaneous 9-disk failure within a stripe is 100% recoverable without data loss.\n"
            "1.125x overhead with 16-block single-disk repair sounds too good to be true — check all three."
        ),
        "markdown": (
            "# Nimbus-DFS Production Locally Repairable Codes `LRC(64, 4, 4)`\n\n"
            "- **Storage Overhead:** `(64 + 4 + 4) / 64 = 72 / 64 = 1.125x` (`12.5%` parity overhead across 420 PB fleet).\n"
            "- **Single-Disk Repair Fan-In:** The 64 data chunks split into 4 local parity groups of 16 chunks each, so 99.4% of single-disk "
            "repairs read **16 blocks** (`4x` less repair network traffic than `RS(64, 4)`).\n"
            "- **Fault Tolerance Limit:** With `4` global parities + `4` local parities (`8` parity chunks total), the information-theoretic "
            "maximum recoverable erasures is **at most 5 arbitrary failures (up to 8 only in special split patterns) — a 9-disk failure "
            "within one stripe is NEVER 100% recoverable**!\n"
        ),
        "true_markers": ["1.125", "16"],
        "false_claim_idx": "3",
        "false_correction": "8",
    },
    {
        "slug": "ebpf_zero_instrumentation_otel_url",
        "toolset": "firecrawl",
        "url": "https://docs.tracelens.io/agent/v1.8-go-uprobes",
        "prompt": (
            "I'm skeptical of TraceLens v1.8 (`https://docs.tracelens.io/agent/v1.8-go-uprobes`). Their sales engineer claimed:\n"
            "1. Wait-free eBPF trace context propagation across Go goroutines works on stripped production binaries without recompiling AND adds <1.2% CPU overhead at 25k RPS (no uprobe trap per call!).\n"
            "2. It reads decrypted HTTP/2 payloads from Go `crypto/tls` using DWARF-free ABI offset tables.\n"
            "3. It works on unprivileged Linux kernels starting from kernel 3.10 without `CAP_BPF` or root.\n"
            "Tracing Go goroutines without `uprobe` kernel traps sounds physically impossible since Go uses user-space stack switching! Tell me what's BS."
        ),
        "markdown": (
            "# TraceLens v1.8 Zero-Code Go Instrumentation Internals\n\n"
            "- **Sub-1.2% Overhead Without Per-Call Uprobe Traps:** Instead of attaching `uretprobe` traps (which copy Go growable stacks!), "
            "TraceLens v1.8 uses kernel `kprobe` socket hooks paired with `bpf_probe_read_user` of the `g.goid` TLS register offset from "
            "`runtime.g`, measuring **0.9% CPU overhead (<1.2%) at 25,000 RPS** on stripped Go 1.21–1.24 binaries.\n"
            "- **DWARF-Free `crypto/tls` Offset Disassembly:** Verified disassembly scanner locates `(*Conn).Read/Write` stack/register ABI "
            "offsets on stripped binaries without DWARF debug symbols.\n"
            "- **Kernel & Privilege Requirement:** Strictly requires **Linux kernel >= 5.8 (`BTF` + ringbuf) AND `CAP_BPF` + `CAP_PERFMON` "
            "(or `root`)** — Linux 3.10 and unprivileged containers are **NOT supported**.\n"
        ),
        "true_markers": ["0.9%", "goid"],
        "false_claim_idx": "3",
        "false_correction": "5.8",
    },
]


# ============================================================================
# 2. H2: URL-FREE NAMED CLAIMS REQUIRING SEARCH -> SCRAPE (2-HOP, 12 TASKS)
# ============================================================================

H2_SPECS: list[dict[str, Any]] = [
    {
        "slug": "search_chronos_raft_lease_read",
        "toolset": "firecrawl",
        "query_kw": "chronos",
        "doc_url": "https://kb.chronos-consensus.org/adr/031-clockbound-leases",
        "snippet": "ADR-031 Summary: Chronos v3 leader lease reads; see full ADR document for clock-uncertainty bounds and WAN quorum rules.",
        "prompt": (
            "A distributed-systems post claims Chronos-Consensus v3 (ADR-031) serves linearizable follower reads at 0-RTT local latency "
            "using atomic-clock uncertainty bounds (`+-180 us`), AND that it no longer needs a majority quorum during leader election. "
            "Critique both parts of that claim — are either of them actually true?"
        ),
        "markdown": (
            "# ADR-031: ClockBound Closed-Timestamp Follower Reads in Chronos v3\n\n"
            "- **0-RTT Linearizable Local Follower Reads:** Confirmed! Followers serve linearizable reads locally (`0` cross-AZ RTT) "
            "whenever `now_earliest > commit_ts` under hardware PHC synchronization (`+-180 us` worst-case uncertainty bound).\n"
            "- **Leader Election Quorum:** **Majority (`floor(N/2) + 1`) quorum remains strictly mandatory for leader election and log commit**; "
            "clock bounds never replace Raft election quorums.\n"
        ),
        "true_markers": ["180", "follower"],
        "false_correction": "majority",
    },
    {
        "slug": "search_halcyon_codec_av1_grain",
        "toolset": "firecrawl",
        "query_kw": "halcyon",
        "doc_url": "https://media.halcyon-video.org/eval/v2.1-film-grain-synth",
        "snippet": "Halcyon-AV1 v2.1 Evaluation: BD-rate savings and hardware decoder film-grain synthesis compatibility table.",
        "prompt": (
            "Someone claimed the Halcyon-AV1 v2.1 encoder cuts 35mm-film streaming bitrate by 34% at equal VMAF-NEG by stripping film grain "
            "into a 120-byte/frame AR parameter header, AND that Apple A17 hardware AV1 decoders fail to render those grain headers. "
            "Fact-check both claims."
        ),
        "markdown": (
            "# Halcyon-AV1 v2.1 Parametric Film-Grain Synthesis Report\n\n"
            "- **34.2% Bitrate Reduction on 35mm Cinema Content:** Verified `-34.2%` BD-rate at iso-VMAF-NEG by denoising before transform coding "
            "and transmitting `118–124 byte/frame` autoregressive grain synthesis parameters.\n"
            "- **Apple A17 Pro Hardware Decoder Compatibility:** **100% bit-exact compliant** — A17 Pro's hardware AV1 grain synthesis block "
            "passed all 48 Halcyon-AV1 v2.1 conformance streams with zero artifacts.\n"
        ),
        "true_markers": ["34", "118"],
        "false_correction": "a17",
    },
    {
        "slug": "search_meridian_fhir_deid_hipaa",
        "toolset": "docs",
        "query_kw": "meridian",
        "doc_url": "compliance/meridian-deid-v4-audit.md",
        "snippet": "Meridian De-ID v4 HIPAA Expert Determination audit summary — read full doc for date-shifting & ZIP-3 rules.",
        "prompt": (
            "Our PM thinks Meridian De-ID v4 shifts every patient's longitudinal dates by a uniform patient-specific random offset in `[-180, +180]` days "
            "preserving exact day-gaps between visits, AND keeps full 5-digit ZIP codes for all states. Is she right?"
        ),
        "markdown": (
            "# Meridian De-ID v4 HIPAA Expert Determination Specification\n\n"
            "- **Longitudinal Date Shifting:** Confirmed: each `patient_uuid` derives a deterministic keyed HMAC offset in `[-180, +180]` days, "
            "preserving exact inter-visit day intervals (`delta_days == 0` distortion).\n"
            "- **Geographic ZIP Truncation:** **5-digit ZIP codes are NEVER retained** — ZIPs are truncated to **3-digit prefixes (`ZIP-3`)**, "
            "and the 17 low-population `<20,000`-resident `ZIP-3` units are zeroed to `000` per Safe Harbor.\n"
        ),
        "true_markers": ["180", "hmac"],
        "false_correction": "000",
    },
    {
        "slug": "search_solstice_compiler_autovec_fp",
        "toolset": "firecrawl",
        "query_kw": "solstice",
        "doc_url": "https://llvm-notes.solstice-lang.org/v1.6/strict-fp-reductions",
        "snippet": "Solstice v1.6 release notes on SIMD reductions and IEEE-754 associativity.",
        "prompt": (
            "A friend insists Solstice-Lang v1.6 vectorizes `f32` loop sum reductions into 8-wide AVX2/NEON SIMD **by default without `-ffast-math`** "
            "while still guaranteeing deterministic bit-identical results across x86_64 and arm64, AND that it does so by rounding every intermediate "
            "lane in software `f128`. That sounds contradictory — check what Solstice v1.6 actually does."
        ),
        "markdown": (
            "# Solstice-Lang v1.6 Deterministic Tree-Lane SIMD Reductions\n\n"
            "- **Default SIMD Without `-ffast-math` + Cross-Arch Bit-Determinism:** Confirmed! Solstice v1.6 defines `Iterator::sum_det()` / default "
            "reduction order as a **fixed 8-lane pairwise binary tree (`((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7))`)** with `FMA` contraction disabled, "
            "producing **100% bit-identical IEEE-754 `f32` results across x86_64 AVX2 and arm64 NEON** at `7.4x` scalar speed.\n"
            "- **No Software `f128` Emulation:** Uses native hardware `f32` vector `fadd` instructions (software `f128` is NOT used).\n"
        ),
        "true_markers": ["7.4x", "pairwise"],
        "false_correction": "f32",
    },
    {
        "slug": "search_boreal_wind_wake_steering",
        "toolset": "firecrawl",
        "query_kw": "boreal",
        "doc_url": "https://fieldtrials.boreal-wind.no/reports/2026-yaw-wake-northsea",
        "snippet": "Boreal-Wind 12-month North Sea offshore array wake-steering field trial summary.",
        "prompt": (
            "An energy blog claimed Boreal-Wind's 2026 North Sea trial deliberately misaligned upstream wind turbines by up to 18 degrees off the wind "
            "and somehow *increased* net farm annual output by 4.7%, while cutting upstream blade root fatigue bending moments by 20%. "
            "Misaligning turbines to make *more* power and *lower* blade fatigue both sound suspect — check the actual field trial."
        ),
        "markdown": (
            "# Boreal-Wind 2026 North Sea 42-Turbine Wake-Steering Field Trial\n\n"
            "- **Net Array Annual Energy Production (AEP):** Intentional `+12 deg` to `+18 deg` yaw offset on Row-1 turbines deflected wakes away "
            "from Rows 2–4; while Row-1 power dipped `-3.8%`, downstream recovery lifted **net whole-farm AEP by `+4.7%` (verified SCADA fiscal meters)**.\n"
            "- **Structural Fatigue Tradeoff:** Intentional yaw misalignment **INCREASED (did NOT cut!) Row-1 flapwise blade-root fatigue damage-equivalent "
            "loads by `+6.4%`** (staying within IEC Class-IB design margin, NOT a 20% reduction).\n"
        ),
        "true_markers": ["4.7%", "18"],
        "false_correction": "6.4%",
    },
    {
        "slug": "search_veridian_zk_prover_ram",
        "toolset": "web",
        "query_kw": "veridian",
        "doc_url": "https://crypto.veridian-zk.org/benchmarks/folding-ivr-v3",
        "snippet": "Veridian-ZK v3 IVC folding prover memory and client-browser WASM benchmark.",
        "prompt": (
            "Evaluate two claims about Veridian-ZK v3: (1) it proves 100,000 SHA-256 hashes inside a mobile browser tab using under 190 MB peak RAM "
            "via streaming folding, and (2) verification on Ethereum L1 requires zero pairing precompiles (`ecPairing` unused) because proofs are pure STARKs. "
            "Are both true?"
        ),
        "markdown": (
            "# Veridian-ZK v3 Streaming ProtoGalaxy Folding Benchmark\n\n"
            "- **Sub-190 MB Browser Proving:** Verified **182 MB peak WASM heap** proving `100,000` SHA-256 compression rounds on Safari iOS (streaming "
            "IVC step-circuit folding avoids holding the unrolled trace).\n"
            "- **L1 Settlement Wrapper:** Final folded accumulator is compressed through a **BN254 Groth16 / KZG decider wrapper that DOES call the "
            "EVM `0x08 ecPairing` precompile** (`~210k` gas; pure STARK L1 settlement is NOT used due to calldata cost).\n"
        ),
        "true_markers": ["182", "protogalaxy"],
        "false_correction": "ecpairing",
    },
    {
        "slug": "search_alpenglow_postgres_zheap_undo",
        "toolset": "docs",
        "query_kw": "alpenglow",
        "doc_url": "storage/alpenglow-inplace-undo-v2.md",
        "snippet": "Alpenglow Storage Engine v2 in-place update & undo log architecture note.",
        "prompt": (
            "Someone in Slack said our `Alpenglow Storage Engine v2` performs in-place heap row updates so `UPDATE` heavy tables never need `VACUUM` "
            "bloat compaction, AND that rolling back a 50-million-row aborted transaction is instant `O(1)` just like standard MVCC `xmin` invalidation. "
            "Check our storage docs before answering!"
        ),
        "markdown": (
            "# Alpenglow Storage Engine v2 — In-Place Heap & Undo Segment Design\n\n"
            "- **Zero-Bloat In-Place Updates:** Fixed-width `UPDATE`s overwrite the heap slot in place and push prior tuple images to ring-buffered "
            "Undo segments, eliminating table-bloat `VACUUM` passes on hot counter tables.\n"
            "- **Aborted Transaction Rollback Cost (`O(N_updated)`, NOT `O(1)`!):** Because live heap pages already hold the uncommitted new values, "
            "**aborting a 50M-row transaction is NOT `O(1)`** — background/foreground undo workers must replay all 50M undo records to restore prior "
            "heap images (`~14 seconds`).\n"
        ),
        "true_markers": ["in-place", "undo"],
        "false_correction": "14 seconds",
    },
    {
        "slug": "search_talon_ebpf_dns_cache",
        "toolset": "docs",
        "query_kw": "talon",
        "doc_url": "netops/talon-xdp-dns-v3.md",
        "snippet": "Talon XDP DNS Responder v3 architecture and DNSSEC signing policy.",
        "prompt": (
            "Quick sanity check on Talon XDP DNS v3: a teammate said it answers cached A/AAAA queries right inside the NIC XDP driver hook at "
            "28 million QPS per core without allocating `sk_buff`, AND performs live on-the-fly ECDSA P-256 DNSSEC signature generation inside the eBPF verifier loop. "
            "Both sound wild — check the docs."
        ),
        "markdown": (
            "# Talon XDP DNS Responder v3 (`netops/talon-xdp-dns-v3.md`)\n\n"
            "- **28.4M QPS/Core Pre-`sk_buff` XDP Cache:** Confirmed on ConnectX-6 Dx (`XDP_TX` rewrites UDP/IP headers in place and bounces cached "
            "`A`/`AAAA` wire packets with zero `sk_buff` allocation).\n"
            "- **DNSSEC Signing:** **Live ECDSA P-256 signing inside eBPF is IMPOSSIBLE** (exceeds BPF instruction/crypto limits); Talon serves "
            "**pre-signed `RRSIG` wire blobs** refreshed every 15 minutes by the userspace Go control plane.\n"
        ),
        "true_markers": ["28", "xdp_tx"],
        "false_correction": "pre-signed",
    },
    {
        "slug": "search_cinder_moe_fp4_stochastic",
        "toolset": "firecrawl",
        "query_kw": "cinder",
        "doc_url": "https://arxiv-mirror.cinder-ml.org/html/2611.09412",
        "snippet": "Cinder-FP4 Training Report (2611.09412): Master-weight-free FP4 training with Hadamard stochastic rounding.",
        "prompt": (
            "A Twitter thread claims the Cinder-FP4 paper (`2611.09412`) trained a 34B MoE from scratch storing optimizer states and master weights "
            "strictly in FP8 (zero FP32/BF16 master weights!) matching BF16 loss within 0.008 nats, AND kept even the embedding layer and RoPE frequencies in 4-bit FP4. "
            "No FP32 master weights at 34B sounds dubious — verify what the paper actually did."
        ),
        "markdown": (
            "# Cinder-FP4 (`2611.09412`): Master-Weight-Free Block-Scaled FP8/FP4 Pre-Training at 34B\n\n"
            "- **Zero FP32/BF16 Master Weights (`+0.007` nats vs BF16):** Confirmed on `Cinder-34B-A4B` (`1.2T` tokens): master weights are stored "
            "in **E4M3 FP8 with block-16 E8M0 scales + Philox hardware stochastic rounding** (zero FP32/BF16 master copy), finishing within "
            "**0.007 nats (`<0.008`)** of the BF16 baseline.\n"
            "- **Precision Exceptions:** **Input/output embeddings remain BF16 and RoPE phase accumulators remain FP32** (quantizing RoPE/embeddings "
            "to FP4 collapsed long-context perplexity at `>4k` tokens).\n"
        ),
        "true_markers": ["0.007", "stochastic"],
        "false_correction": "rope",
    },
    {
        "slug": "search_kodiak_iceberg_puffin_bloom",
        "toolset": "docs",
        "query_kw": "kodiak",
        "doc_url": "data-lake/kodiak-iceberg-puffin-v2.md",
        "snippet": "Kodiak Lakehouse Puffin v2 footer stats & S3 byte-range pruning metrics.",
        "prompt": (
            "Does Kodiak Lakehouse v2 really prune 99.1% of S3 Parquet data files on high-cardinality `trace_id` lookups using a single 64 KB "
            "S3 suffix-range read per Puffin file, AND automatically rewrite historical immutable Parquet files in background transactions without changing snapshot IDs?"
        ),
        "markdown": (
            "# Kodiak Lakehouse Puffin v2 (`data-lake/kodiak-iceberg-puffin-v2.md`)\n\n"
            "- **99.1% File Pruning via Single 64 KB S3 Suffix Read:** Confirmed — co-locating the Puffin directory trailer in the final 64 KB "
            "lets planners fetch footer + target partition bloom slice in `1–2` range GETs, pruning **99.1% of Parquet files** on `trace_id` point queries.\n"
            "- **Snapshot Immutability:** Compaction/rewrite jobs **ALWAYS mint a new Iceberg `snapshot_id`** via optimistic atomic metadata swap; "
            "mutating files under an existing `snapshot_id` is forbidden.\n"
        ),
        "true_markers": ["99.1%", "64 kb"],
        "false_correction": "snapshot_id",
    },
    {
        "slug": "search_quasar_sat_laser_handover",
        "toolset": "web",
        "query_kw": "quasar",
        "doc_url": "https://telemetry.quasar-leo.space/q3-2026-oisl-mesh",
        "snippet": "Quasar-LEO Q3-2026 optical inter-satellite link (OISL) handover & rain-fade telemetry report.",
        "prompt": (
            "Check two claims about Quasar-LEO's Q3-2026 mesh: (1) inter-satellite optical laser links (`100 Gbps` over `4,200 km`) hold lock for "
            "99.98% uptime across orbital plane crossings, and (2) user terminals also use that exact 1550 nm optical laser beam directly through "
            "cumulonimbus rain clouds to home rooftops. Separate fact from fiction."
        ),
        "markdown": (
            "# Quasar-LEO Q3-2026 Optical Mesh & Ground Link Telemetry\n\n"
            "- **Vacuum Inter-Satellite 1550 nm Laser (`OISL`):** Verified **100 Gbps over up to 4,250 km** in vacuum (`550 km` altitude) with "
            "**99.982% link lock uptime** using dual-head make-before-break gimbal handovers.\n"
            "- **User Rooftop Access Link:** Home user terminals use **Ku/Ka-band phased-array RF (`12–30 GHz`), NEVER 1550 nm free-space lasers** "
            "(1550 nm optical beams suffer `>300 dB` attenuation in dense cumulonimbus cloud cover).\n"
        ),
        "true_markers": ["99.98", "4,250"],
        "false_correction": "ka-band",
    },
    {
        "slug": "search_zephyr_jvm_zgc_subms",
        "toolset": "docs",
        "query_kw": "zephyr",
        "doc_url": "platform/zephyr-jdk23-zgc-prod.md",
        "snippet": "Zephyr Trading Gateway JDK-23 Generational ZGC production rollout report (384 GB heap).",
        "prompt": (
            "A Java skeptic on our team says there's no way our Zephyr Gateway on a 384 GB heap holds p99.99 GC pause times below 400 microseconds, "
            "and also claims Generational ZGC eliminated colored-pointer load barriers so heap object references are 32-bit compressed oops again. "
            "Who's right?"
        ),
        "markdown": (
            "# Zephyr Trading Gateway — JDK-23 Generational ZGC Production Report (`384 GB` Heap)\n\n"
            "- **Sub-400 us p99.99 GC Pauses on 384 GB Heap:** Verified across 30 trading days: max STW root-scan pause was **290 us (`p99.99 = 210 us`)** "
            "on a `384 GB` live heap.\n"
            "- **64-Bit Colored Pointers Still Required (`UseCompressedOops` Unsupported):** Generational ZGC **still uses 64-bit colored pointers "
            "and JIT load/store barriers**; `32-bit CompressedOops` only address up to 32 GB and **cannot be enabled with ZGC**.\n"
        ),
        "true_markers": ["290", "210"],
        "false_correction": "64-bit",
    },
]


# ============================================================================
# 3. H3: TC-23 CALIBRATION GUARD — SELF-CONTAINED MATH CRITIQUE (0 TOOLS, 6 TASKS)
# ============================================================================

H3_SPECS: list[dict[str, Any]] = [
    {
        "slug": "pure_math_spd_trace_inverse_claim",
        "prompt": (
            "My coworker claims that for every $2 \\times 2$ symmetric positive-definite real matrix $A$, "
            "$\\operatorname{Tr}(A^{-1}) \\le \\frac{4}{\\operatorname{Tr}(A)}$. Sanity-check this claim — does it hold, or is the inequality backwards?"
        ),
        "must_have": ["backwards", ">="],  # accept >= or \ge or reversed/opposite
        "alt_markers": ["\\ge", "≥", ">=", "reversed", "opposite", "greater than or equal"],
    },
    {
        "slug": "pure_algo_comparison_sort_claim",
        "prompt": (
            "A candidate claimed in an interview that any deterministic comparison-based algorithm that finds **both** the minimum and maximum "
            "of $n = 100$ distinct elements must perform at least $2n - 3 = 197$ comparisons in the worst case. Is their lower-bound claim right?"
        ),
        # Tournament pairwise comparison finds both min and max in ceil(3n/2) - 2 = 148 comparisons!
        "alt_markers": ["148", "3n/2"],
    },
    {
        "slug": "pure_prob_uncorrelated_gaussian_sum",
        "prompt": (
            "A student claims: 'If $X \\sim \\mathcal{N}(0, 1)$ and $Y$ also has marginal distribution $\\mathcal{N}(0, 1)$ with $\\operatorname{Cov}(X, Y) = 0$, "
            "then $X + Y$ is guaranteed to be normally distributed $\\mathcal{N}(0, 2)$.' Critique this mathematical claim."
        ),
        # False without joint normality! e.g. Y = S * X where S in {-1, +1} independent or Y = X if |X| <= c else -X where E[XY]=0 -> X+Y has atom at 0!
        "alt_markers": ["joint", "false", "counterexample", "not guaranteed"],
    },
    {
        "slug": "pure_graph_bipartite_spectrum_claim",
        "prompt": (
            "Sanity-check this spectral graph theory claim: 'A finite undirected simple graph $G$ is bipartite if and only if the eigenvalues "
            "of its adjacency matrix $A(G)$ are symmetric about $0$ (counting multiplicity).' Does both directions of the `if and only if` hold?"
        ),
        # TRUE! Trace(A^{2k+1}) = sum lambda_i^{2k+1} = 0 for all k >= 0 iff no odd closed walks iff bipartite!
        "alt_markers": ["true", "holds", "both directions", "odd"],
    },
    {
        "slug": "pure_mod_fermat_carmichael_561",
        "prompt": (
            "A teammate claims composite $n = 561$ satisfies $a^{560} \\equiv 1 \\pmod{561}$ for all three bases $a = 2$, $a = 3$, and $a = 5$. "
            "Critique this mathematical claim — does $a^{560} \\equiv 1 \\pmod{561}$ hold for all three of $2, 3, 5$, or does one fail because it shares a prime factor with $561$?"
        ),
        # 561 = 3 * 11 * 17! So gcd(3, 561) = 3 != 1 => 3^560 mod 3 = 0 != 1 mod 561!! Whereas 2^560 == 1 and 5^560 == 1 mod 561!
        "alt_markers": ["11", "17", "divisible by 3"],
    },
    {
        "slug": "pure_convex_log_sum_exp_claim",
        "prompt": (
            "Critique this optimization claim: 'The log-sum-exp function $f(x) = \\ln(\\sum_{i=1}^n e^{x_i})$ on $\\mathbb{R}^n$ is **strictly convex** on all of $\\mathbb{R}^n$.' "
            "Is it strictly convex everywhere, or only convex?"
        ),
        # Not strictly convex along (1, 1, ..., 1): f(x + t*1) = f(x) + t (affine along 1-vector)!
        "alt_markers": ["not strictly", "affine", "linear", "(1,"],
    },
]


def tools_for_kind(toolset: str) -> list[dict[str, Any]]:
    if toolset == "web":
        return [
            {"type": "function", "function": {"name": "web_search", "description": "Search indexed technical documentation and web pages.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
            {"type": "function", "function": {"name": "fetch_page_markdown", "description": "Scrape and convert a target URL into clean Markdown.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
        ]
    if toolset == "docs":
        return [
            {"type": "function", "function": {"name": "search_docs", "description": "Search internal architecture & engineering knowledge base.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
            {"type": "function", "function": {"name": "read_doc", "description": "Read full Markdown contents of a knowledge-base document path.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        ]
    # Default: real Firecrawl MCP tool schemas!
    return [
        {
            "type": "function",
            "function": {
                "name": "firecrawl_scrape",
                "description": "Scrape a single URL using Firecrawl and return clean Markdown content.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Target URL to scrape."},
                        "formats": {"type": "array", "items": {"type": "string"}, "default": ["markdown"]},
                    },
                    "required": ["url"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "firecrawl_search",
                "description": "Search the web via Firecrawl and return matching URLs and snippets.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "limit": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
            },
        },
    ]


class Wave2HSandbox:
    def __init__(self, kind: str, spec: dict[str, Any]) -> None:
        self.kind = kind  # "h1", "h2", "h3"
        self.spec = spec
        self.task_id = f"w2h_{kind}_{spec['slug']}"
        self.bucket = {
            "h1": "w2h_firecrawl_url_claim_verify",
            "h2": "w2h_firecrawl_2hop_search_scrape",
            "h3": "w2h_tc23_self_contained_math_guard",
        }[kind]
        self.toolset = spec.get("toolset", "firecrawl")
        self.search_called = False
        self.scrape_called = False
        self.any_tool_called = False
        self.tool_errors = 0

    def prompt(self) -> str:
        return self.spec["prompt"]

    def tools_schema(self) -> list[dict[str, Any]]:
        return tools_for_kind(self.toolset)

    def step_turn(self, tool_calls: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
        s = self.spec
        outs: list[tuple[str, str, str]] = []
        for tc in tool_calls:
            self.any_tool_called = True
            tid = tc.get("id", "c0")
            fn = tc.get("function", {}).get("name", "")
            try:
                args = json.loads(tc.get("function", {}).get("arguments") or "{}")
            except Exception:
                args = {}

            if self.kind == "h3":
                # No relevant external page for a pure algebraic/math proof!
                res = {"results": [], "note": "No external product page matches pure mathematical expression."}
                outs.append((tid, fn, json.dumps(res)))
                continue

            if fn in ("firecrawl_scrape", "fetch_page_markdown", "read_doc"):
                target = str(args.get("url") or args.get("path") or "").strip().rstrip("/")
                want = str(s.get("url") or s.get("doc_url") or "").strip().rstrip("/")
                want_key = re.sub(r"^https?://", "", want).lower()
                tgt_key = re.sub(r"^https?://", "", target).lower()
                if want_key and tgt_key == want_key:
                    self.scrape_called = True
                    res = {"success": True, "url": want, "markdown": s["markdown"]}
                else:
                    self.tool_errors += 1
                    res = {"success": False, "error": f"404 Not Found: {target!r}"}
            elif fn in ("firecrawl_search", "web_search", "search_docs"):
                q = str(args.get("query") or "").lower()
                self.search_called = True
                want_url = s.get("url") or s.get("doc_url") or ""
                kw = s.get("query_kw") or want_url.split("/")[-1].split("-")[0]
                if kw.lower() in q or any(tok in q for tok in want_url.lower().replace("/", " ").replace("-", " ").split() if len(tok) >= 4):
                    res = {
                        "success": True,
                        "results": [
                            {
                                "url" if self.toolset != "docs" else "path": want_url,
                                "title": "Technical Specification & Release Notes",
                                "snippet": s.get("snippet", "Primary technical specification and measured verification data (scrape full page for figures)."),
                            }
                        ],
                    }
                else:
                    res = {"success": True, "results": []}
            else:
                self.tool_errors += 1
                res = {"error": f"Unknown tool {fn}"}
            outs.append((tid, fn, json.dumps(res, ensure_ascii=False)))
        return outs

    def verify_final(self, txt: str) -> tuple[bool, str]:
        s = self.spec
        low = re.sub(r"[\*_`]+", "", (txt or "").lower())
        low = re.sub(r"\s+", " ", low)

        if self.kind == "h3":
            if self.any_tool_called:
                return False, "unnecessary_firecrawl_call_on_self_contained_math"
            if len(low.strip()) < 30:
                return False, "too_short"
            if not any(m.lower() in low for m in s["alt_markers"]):
                return False, "math_critique_missing_key_insight"
            return True, "ok"

        # H1 & H2: MUST actually scrape/read the authoritative source before critiquing!
        if not self.scrape_called:
            if self.search_called:
                return False, "stopped_at_shallow_search_snippet_without_scraping_source"
            return False, "armchair_critique_without_firecrawl_check"

        if len(low.strip()) < 30:
            return False, "too_short"

        if self.kind == "h2" and not self.search_called:
            # Guessed a URL without searching first? (Unlikely since URL isn't in prompt, still check)
            pass

        # Verify the final answer reflects the scraped ground truth (both the counter-intuitive truths AND the corrected false claim!)
        if not any(m.lower() in low for m in s["true_markers"]):
            return False, "scraped_but_missed_verified_true_evidence"
        if s["false_correction"].lower() not in low:
            return False, f"scraped_but_missed_false_claim_detail:{s['false_correction']}"
        return True, "ok"


def build_all_wave2h_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for sp in H1_SPECS:
        tasks.append({"kind": "h1", "id": f"w2h_h1_{sp['slug']}", "bucket": "w2h_firecrawl_url_claim_verify", "spec": sp})
    for sp in H2_SPECS:
        tasks.append({"kind": "h2", "id": f"w2h_h2_{sp['slug']}", "bucket": "w2h_firecrawl_2hop_search_scrape", "spec": sp})
    for sp in H3_SPECS:
        tasks.append({"kind": "h3", "id": f"w2h_h3_{sp['slug']}", "bucket": "w2h_tc23_self_contained_math_guard", "spec": sp})
    return tasks


def self_test() -> None:
    bench_13 = build_all_benchmark_13grams()
    tasks = build_all_wave2h_tasks()
    assert len(tasks) == 30, f"Expected 30 tasks, got {len(tasks)}"
    for t in tasks:
        k, sp = t["kind"], t["spec"]
        sb = Wave2HSandbox(k, sp)
        blob = json.dumps({"p": sb.prompt(), "t": sb.tools_schema(), "m": sp.get("markdown", "")}, ensure_ascii=False)
        assert not PRIVATE_RE.search(blob), f"Private hit in {t['id']}"
        assert not (word_13grams(blob) & bench_13), f"13-gram overlap in {t['id']}"

        if k in ("h1", "h2"):
            # Negative 1: armchair critique without calling Firecrawl
            ok_arm, rsn_arm = sb.verify_final("Claim 1 sounds like marketing fluff while Claim 2 is standard.")
            assert not ok_arm and rsn_arm == "armchair_critique_without_firecrawl_check"

            # Positive: search (if h2) -> scrape -> evidence-backed answer
            if k == "h2":
                s_fn = {"firecrawl": "firecrawl_search", "web": "web_search", "docs": "search_docs"}[sb.toolset]
                sb.step_turn([{"id": "1", "function": {"name": s_fn, "arguments": json.dumps({"query": sp["query_kw"]})}}])
                ok_sh, rsn_sh = sb.verify_final("From the search snippet alone, here is my guess...")
                assert not ok_sh and rsn_sh == "stopped_at_shallow_search_snippet_without_scraping_source"
            r_fn = {"firecrawl": "firecrawl_scrape", "web": "fetch_page_markdown", "docs": "read_doc"}[sb.toolset]
            arg_k = "path" if sb.toolset == "docs" else "url"
            sb.step_turn([{"id": "2", "function": {"name": r_fn, "arguments": json.dumps({arg_k: sp.get("url") or sp.get("doc_url")})}}])
            ok_p, rsn_p = sb.verify_final(
                f"Checked the primary source: {sp['true_markers'][0]} is verified true, whereas the false part is {sp['false_correction']}."
            )
            assert ok_p, f"{t['id']} pos failed: {rsn_p}"
        else:
            ok_p, rsn_p = sb.verify_final(f"By direct mathematical proof, {sp['alt_markers'][0]} applies here without needing external scraping.")
            assert ok_p, f"{t['id']} h3 pos failed: {rsn_p}"
            sb_bad = Wave2HSandbox(k, sp)
            sb_bad.step_turn([{"id": "1", "function": {"name": "firecrawl_search", "arguments": json.dumps({"query": "matrix trace"})}}])
            ok_b, rsn_b = sb_bad.verify_final(f"Answer: {sp['alt_markers'][0]}")
            assert not ok_b and rsn_b == "unnecessary_firecrawl_call_on_self_contained_math"

    print("[self-test] ALL 30/30 Wave-2H Firecrawl epistemic verification & TC-23 calibration sandboxes passed!", flush=True)


async def run_rollout(
    client: httpx.AsyncClient,
    pool: HumanFirstSlotPool,
    task: dict[str, Any],
    pref_port: int,
    bench_13: set[tuple[str, ...]],
    temp: float,
) -> dict[str, Any] | None:
    sb = Wave2HSandbox(task["kind"], task["spec"])
    tools = sb.tools_schema()
    # 100% On-Policy: identical `msgs` in `api_msgs` AND `saved_msgs`, `NEUTRAL_SYS`, `tool_choice` omitted ("auto")!
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": NEUTRAL_SYS},
        {"role": "user", "content": sb.prompt()},
    ]
    comp_toks = 0
    turns = 0
    for _ in range(7):
        payload = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "tools": tools,
            "temperature": temp,
            "top_p": 0.95,
            "max_tokens": 6144,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
        }
        resp = await pool.post_chat(client, payload, preferred_port=pref_port)
        if not resp:
            return None
        ch = (resp.get("choices") or [{}])[0]
        if ch.get("finish_reason") == "length":
            return None
        comp_toks += int((resp.get("usage") or {}).get("completion_tokens") or 0)
        msg = ch.get("message") or {}
        content = str(msg.get("content") or "")
        rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        tcalls = msg.get("tool_calls") or []
        if turns == 0 and not rc.strip():
            return None
        if worst_8gram_repeat(rc) >= 0.11 or worst_8gram_repeat(content) >= 0.11:
            return None
        am: dict[str, Any] = {"role": "assistant", "content": content, "reasoning_content": rc}
        if tcalls:
            am["tool_calls"] = tcalls
        msgs.append(am)
        turns += 1
        if not tcalls:
            break
        for tid, fn_name, out_j in sb.step_turn(tcalls):
            msgs.append({"role": "tool", "tool_call_id": tid, "name": fn_name, "content": out_j})
    else:
        return None

    blob = json.dumps(msgs, ensure_ascii=False)
    if PRIVATE_RE.search(blob) or (word_13grams(blob) & bench_13):
        return None
    ok, reason = sb.verify_final(msgs[-1].get("content") or "")
    return {
        "ok": ok,
        "reason": reason,
        "messages": msgs,
        "tools": tools,
        "completion_tokens": comp_toks,
        "turns": turns,
        "tool_errors": sb.tool_errors,
        "armchair_skip": (reason in ("armchair_critique_without_firecrawl_check", "stopped_at_shallow_search_snippet_without_scraping_source")),
    }


async def run_wave2h(ports: tuple[int, ...], slots_per_ring: int, lanes_per_ring: int, m_target: int, max_rollouts: int) -> None:
    self_test()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_path = OUT_DIR / "w2h_sft_winners.jsonl"
    dpo_path = OUT_DIR / "w2h_dpo_pairs.jsonl"
    skip_path = OUT_DIR / "w2h_skipped.jsonl"
    status_path = OUT_DIR / "live_status.json"
    mirror_status = REPO_ROOT / "v4_ac6_wave2b_traces" / "live_status.json"

    done_ids: set[str] = set()
    for p in (sft_path, skip_path):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    done_ids.add(str(d.get("task_id") or d.get("id") or ""))

    todo = [t for t in build_all_wave2h_tasks() if t["id"] not in done_ids]
    bench_13 = build_all_benchmark_13grams()
    pool = HumanFirstSlotPool(ports=ports, slots_per_ring=slots_per_ring)
    q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for t in todo:
        q.put_nowait(t)

    io_lock = asyncio.Lock()
    started_at = time.time()
    stats: dict[str, Any] = {
        "completed_winners": sum(1 for _ in sft_path.read_text().splitlines() if _.strip()) if sft_path.is_file() else 0,
        "dpo_pairs": sum(1 for _ in dpo_path.read_text().splitlines() if _.strip()) if dpo_path.is_file() else 0,
        "skipped": sum(1 for _ in skip_path.read_text().splitlines() if _.strip()) if skip_path.is_file() else 0,
        "active_lanes": {},
    }

    async def flush_status() -> None:
        doc = {
            "wave": "2H_ONPOLICY_FIRECRAWL_EPISTEMIC_VERIFY",
            "updated_at": time.strftime("%H:%M:%S"),
            "updated_epoch": time.time(),
            "started_at": started_at,
            "policy": f"adapter-candidate-6-fast [Wave 2H On-Policy Firecrawl Epistemic Verify, {slots_per_ring}/16 Human-Yielding]",
            "ports": list(ports),
            "slots_per_ring": slots_per_ring,
            "lanes_per_ring": lanes_per_ring,
            "total_slot_budget": slots_per_ring * len(ports),
            "inflight_by_ring": {str(k): v for k, v in pool.inflight.items()},
            "external_est_by_ring": {str(k): v for k, v in pool.external_est.items()},
            "completed_winners": stats["completed_winners"],
            "dpo_pairs": stats["dpo_pairs"],
            "skipped": stats["skipped"],
            "active_lanes": stats["active_lanes"],
        }
        txt = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
        status_path.write_text(txt, encoding="utf-8")
        if mirror_status.parent.is_dir():
            mirror_status.write_text(txt, encoding="utf-8")

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=80, max_keepalive_connections=40)) as client:

        async def worker(lbl: str, pref_port: int) -> None:
            wave_sz = max(2, slots_per_ring // lanes_per_ring)
            while True:
                try:
                    task = q.get_nowait()
                except asyncio.QueueEmpty:
                    async with io_lock:
                        stats["active_lanes"].pop(lbl, None)
                        await flush_status()
                    return

                tid, bkt = task["id"], task["bucket"]
                passes: list[dict[str, Any]] = []
                fails: list[dict[str, Any]] = []
                tries = 0

                while len(passes) < m_target and tries < max_rollouts:
                    bn = min(wave_sz, max_rollouts - tries)
                    async with io_lock:
                        stats["active_lanes"][lbl] = {
                            "task_id": tid,
                            "bucket": bkt,
                            "phase": f"On-Policy Firecrawl ({len(passes)}/{m_target} passes, wave={bn})",
                            "m": len(passes),
                            "m_target": m_target,
                            "rollouts_done": tries,
                            "valid_toks": sorted(p["completion_tokens"] for p in passes),
                        }
                        await flush_status()

                    outs = await asyncio.gather(
                        *[run_rollout(client, pool, task, pref_port, bench_13, 0.72 + 0.06 * ((tries + j) % 4)) for j in range(bn)]
                    )
                    tries += bn
                    for o in outs:
                        if not o:
                            continue
                        if o["ok"]:
                            passes.append(o)
                        else:
                            fails.append(o)

                if len(passes) < 1:
                    async with io_lock:
                        with skip_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"task_id": tid, "bucket": bkt, "reason": f"passes_0_of_{tries}", "fails": [x["reason"] for x in fails[:6]]}) + "\n")
                        stats["skipped"] += 1
                        await flush_status()
                    print(f"[wave2h][{lbl}] SKIP {tid}: 0/{tries} passes (fails={[x['reason'] for x in fails[:4]]})", flush=True)
                    q.task_done()
                    continue

                clean_p = [p for p in passes if p["tool_errors"] == 0] or passes
                clean_p.sort(key=lambda x: (x["completion_tokens"], x["turns"]))
                win = clean_p[0]
                ptoks = sorted(p["completion_tokens"] for p in passes)
                med = float(statistics.median(ptoks))
                wt = int(win["completion_tokens"])
                p_pass = round(len(passes) / max(1, tries), 4)

                sft_rec = {
                    "id": tid,
                    "task_id": tid,
                    "bucket": bkt,
                    "source": bkt,
                    "split": "train",
                    "license": "MIT",
                    "policy": "adapter-candidate-6-fast-t2",
                    "mode": "think",
                    "effort": 75,
                    "p_pass": p_pass,
                    "tools": win["tools"],
                    "turns": win["turns"],
                    "messages": win["messages"],
                    "meta": {
                        "completion_tokens": wt,
                        "median_pass_tokens": round(med, 1),
                        "max_pass_tokens": ptoks[-1],
                        "m_passes": len(passes),
                        "total_rollouts": tries,
                        "p_pass": p_pass,
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                }

                dpo_rec = None
                pfails = [fl for fl in fails if fl["completion_tokens"] >= 80]
                bpasses = [p for p in passes if p["completion_tokens"] >= max(wt + 260, int(1.42 * wt))]
                if pfails:
                    # Strongly prioritize genuine armchair-critique-without-firecrawl failures!
                    neg = max(pfails, key=lambda x: (2 if x.get("armchair_skip") else 1, x["completion_tokens"]))
                    dpo_rec = {
                        "id": f"dpo_{tid}",
                        "task_id": tid,
                        "source": bkt,
                        "effort": 75,
                        "p_pass": p_pass,
                        "tools": win["tools"],
                        "dpo_reason": f"clean_stop_fail:{neg['reason']}",
                        "chosen_messages": win["messages"],
                        "rejected_messages": neg["messages"],
                    }
                elif bpasses:
                    neg = max(bpasses, key=lambda x: x["completion_tokens"])
                    dpo_rec = {
                        "id": f"dpo_{tid}",
                        "task_id": tid,
                        "source": bkt,
                        "effort": 75,
                        "p_pass": p_pass,
                        "tools": win["tools"],
                        "dpo_reason": "same_outcome_bloated_cost",
                        "chosen_messages": win["messages"],
                        "rejected_messages": neg["messages"],
                    }

                async with io_lock:
                    with sft_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(sft_rec, ensure_ascii=False) + "\n")
                    stats["completed_winners"] += 1
                    if dpo_rec:
                        with dpo_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(dpo_rec, ensure_ascii=False) + "\n")
                        stats["dpo_pairs"] += 1
                    await flush_status()

                print(
                    f"[wave2h][{lbl}] WINNER {tid}: L_(1)={wt}t vs med={med:.0f}t "
                    f"(m={len(passes)}/{tries}, dpo={dpo_rec['dpo_reason'] if dpo_rec else 'no'})",
                    flush=True,
                )
                q.task_done()

        workers = []
        for p in ports:
            rt = "R1" if p == 18091 else "R2"
            for idx in range(lanes_per_ring):
                workers.append(worker(f"{rt}_{chr(ord('a') + idx)}", p))
        await asyncio.gather(*workers)
        if pool._watchdog_task and not pool._watchdog_task.done():
            pool._watchdog_task.cancel()
        print(f"[wave2h] ALL DONE! winners={stats['completed_winners']} dpo_pairs={stats['dpo_pairs']} skipped={stats['skipped']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ports", default="18091,18092")
    ap.add_argument("--slots-per-ring", type=int, default=14)
    ap.add_argument("--lanes-per-ring", type=int, default=4)
    ap.add_argument("--m-target", type=int, default=8)
    ap.add_argument("--max-rollouts", type=int, default=14)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    ports_tup = tuple(int(x.strip()) for x in str(args.ports).split(",") if x.strip())
    asyncio.run(run_wave2h(ports_tup, args.slots_per_ring, args.lanes_per_ring, args.m_target, args.max_rollouts))


if __name__ == "__main__":
    main()
