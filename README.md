> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things may break. Audit the code yourself, or with
> your own agent before using.

# Mixed Density Parity Check code

**Mix-DPC** is a systematic, sliding-window erasure code for latency-sensitive
reliable UDP with HARQ.

Two parity layers run over the same stream of source symbols:

- **LDPC** (sparse) — a windowed sparse LT code over GF(2) powered by
  [`fgraph`](https://github.com/nanithefkuc/fgraph). A repair symbol is the XOR
  of a few source symbols drawn from a sliding window; recovery is XOR-only
  peeling. Cheap, and it handles the bulk of the losses.
- **HDPC** (dense) — local MDS Cauchy parity over GF(256). Received repairs are
  kept as dense equations and merged with stalled LDPC rows (`fgraph::residual`)
  into one unified residual solve via [`gfm`](https://crates.io/crates/gfm)
  (`gfm::hybrid::Hybrid`). This resolves local stopping sets peeling cannot,
  and yields the *exact* number of independent symbols still needed.

The code is **systematic**: source symbols travel unchanged, so a clean path
costs nothing to decode and the only unknowns are the symbols actually lost.
The window is bounded by caller-supplied deadlines rather than a fixed block
size, so the decoder never waits on a symbol that could no longer be useful.

The library builds under `#![no_std]` with `alloc`, enforces
`#![forbid(unsafe_code)]`, and performs **no heap allocation** in steady-state
encode and decode — verified by `tests/zero_alloc.rs` using a counting global
allocator (see [`UNSAFE.md`](UNSAFE.md)).

## Status

Not published to crates.io (`publish = false`), and there are no plans to
publish it there. Depend on it by git:

```toml
[dependencies]
mix-dpc = { git = "https://github.com/nanithefkuc/mix-dpc" }
```

Requires Rust `1.93` or newer (edition `2024`). GF(256) scalar arithmetic and
runtime-dispatched byte/field kernels come from
[`fgf`](https://crates.io/crates/fgf) (`=4.5.0`), online sparse peeling and
residual bridging from [`fgraph`](https://github.com/nanithefkuc/fgraph)
(`=0.1.0`), and unified GF(256) sparse-to-dense elimination from
[`gfm`](https://crates.io/crates/gfm) (`=2.2.3`).

## Example

Encode a short stream, lose a burst of source symbols, and recover it from HDPC
repairs alone.

```rust
use mix_dpc::{Config, Decoder, Encoder, HdpcHeader};

let cfg = Config {
    symbol_len: 64,
    window: 16,
    dc: 3,
    gen_k: 32,
    stride: 32,
    m: 8,
    gen_retain: 4,
};

// --- sender ---
let mut enc = Encoder::new(cfg).unwrap();
let sources: Vec<Vec<u8>> = (0..32u8).map(|i| vec![i; cfg.symbol_len]).collect();
let mut repairs = Vec::new();
for s in &sources {
    enc.push_source(s);
    for gen_id in enc.take_completed_generations() {
        for j in 0..cfg.m {
            let payload = enc.hdpc_repair(gen_id, j).expect("just completed");
            let header = HdpcHeader { gen_id, repair_local: j as u16 };
            repairs.push((header, payload.to_vec()));
        }
    }
}

// --- receiver: symbols 4..8 never arrive ---
let mut dec = Decoder::new(cfg).unwrap();
for (i, s) in sources.iter().enumerate() {
    if !(4..8).contains(&i) {
        dec.ingest_source(i as u64, s);
    }
}
assert!(!dec.is_known(5));

for (header, payload) in &repairs {
    dec.ingest_hdpc_repair(*header, payload);
}

assert_eq!(dec.drain_recovered().collect::<Vec<_>>(), vec![4, 5, 6, 7]);
assert_eq!(dec.residual_deficiency(), 0);
```

## The API

| Type | Role |
| --- | --- |
| `Config` | Geometry. Both peers must agree on it exactly; none of it travels on the wire. |
| `ReceiverLimits` | Explicit live-span bounds (`max_live_vars`, `max_repair_span`, `max_pending_checks`, `pool_capacity`) for bounded streaming receivers (`with_limits`). |
| `Encoder` / `Decoder` | The codec, driven symbol by symbol. |
| `StreamSender` / `StreamReceiver` | Policy on top: when to emit repairs, when to request HARQ top-ups, and when to give up. |
| `RepairHeader` / `HdpcHeader` | The metadata a repair symbol must carry. |
| `ConfigError` | Parameter and receiver-limit validation errors on construction. |
| `IngestError` / `IngestOutcome` | Checked ingestion, retirement, and query status (`Accepted`, `Duplicate`, `Retired`) and failure diagnostics. |

Key points to know:

- **Prefer checked `try_*` APIs for untrusted wire inputs:** Checked
  ingestion, retirement, and query methods return `Result<IngestOutcome, IngestError>`
  or `Result<_, IngestError>`. Preflight rejections (`InvalidHeader`,
  `LiveSpanExceeded`, `IndexNotRepresentable`, `HorizonRegressed`) leave
  receiver state untouched; algebraic contradictions return `Inconsistent` and
  latch failure (`DecoderFailed`) until `Decoder::reset` is called. Legacy
  unchecked methods preserve their signatures under a fail-safe failure-latching
  policy rather than corrupting state or panicking on malformed headers.
- **`ReceiverLimits` bounds memory:** `Decoder::new` and `StreamReceiver::new`
  apply `ReceiverLimits::default_for(cfg)`; use `with_limits` to tighten or tune
  live variable, repair-index, pending-check, and buffer-pool limits.
- **`Decoder::drain_recovered`** tells you which indices just became
  deliverable, so a transport never has to poll `is_known` per index.
- **`Decoder::residual_deficiency` and HARQ precision:** `residual_deficiency`
  is exact (`|missing| - rank` over the combined LDPC+HDPC system). Within a
  generation, HDPC parity is MDS over `gen_k + m` symbols (`gen_k + m <= 256`),
  so fresh unsent repairs for that generation (`StreamSender::serve_nack`) supply
  independent equations up to the generation's remaining `m` repairs while it
  remains in `gen_retain`. Across multiple generations, `StreamReceiver::nacks`
  distributes the exact global deficit across eligible in-deadline generations
  (`RepairRequest { gen_id, deficiency }`) capped by each generation's
  undetermined count rather than assuming repairs from one generation cover
  missing symbols in another.
- **`_into` variants** (`nacks_into`, `advance_into`,
  `drain_completed_generations`) append into a caller-owned buffer for loops
  that must not allocate.
- **`ingest_source_owned`** takes the datagram's buffer instead of copying it;
  `take_recycled` hands a spent buffer back for reuse.

## Wire format

Payload bytes are opaque, but a repair symbol cannot be used without a little
metadata. `mix_dpc::packet` fixes that metadata's layout so independent
implementations interoperate. Both headers are fixed-size and big-endian:

| Header | Size | Layout |
| --- | --- | --- |
| `RepairHeader` (LDPC) | 20 B | `repair_index: u64` \| `window_base: u64` \| `window_span: u32` |
| `HdpcHeader` | 10 B | `gen_id: u64` \| `repair_local: u16` |

There is deliberately **no** discriminant byte, no length prefix, and no header
for source symbols. Framing, packet typing, and carrying a source symbol's index
belong to the transport; Mix-DPC serializes only what the decoder cannot
reconstruct on its own.

Source symbols are transmitted verbatim — the code is systematic, so there is
nothing to encode for them.

## Choosing a geometry

There is no default `Config`, on purpose: geometry is a channel-specific
tradeoff, and a wrong default is worse than an explicit choice.

As a starting point for a **bursty cellular link** (measured with
`examples/sim_4g` on a Gilbert–Elliott channel at ~2.6% mean loss, mean burst ~8,
with logical tick TTL/RTT budgets):

```rust
use mix_dpc::Config;

let cfg = Config {
    symbol_len: 1200, // your MTU budget
    window: 64,
    dc: 3,
    gen_k: 32,
    stride: 32,
    m: 16,
    gen_retain: 8,
};
```

Paired with an emission policy of ~1 LDPC repair per 8 source symbols and ~2
proactive HDPC repairs per generation, with HARQ topping up the remaining
deficiency on deficient generations:

```rust
use mix_dpc::SenderPolicy;

let policy = SenderPolicy { ldpc_period: 8, proactive_hdpc: 2 };
```

What the knobs do, and what the simulation showed:

- `dc = 3` is the peeling sweet spot. Lower degrees cover too little; higher
  degrees make stopping sets more likely and cost more XOR work.
- `window = 64` beats `window = 32` at equal cost (0.050% vs 0.083% residual).
- **Overlapping generations are not worth it.** `gen_k = 64, stride = 32`
  measured *worse* than non-overlapping (0.222% vs 0.050%) for the same
  overhead: each generation covers twice the span for the same `m`, so its
  parity is spread thinner. Keep `stride == gen_k` unless you have measured
  otherwise on your own channel.
- The HDPC layer recovers **~95% of what LDPC alone misses** — residual drops
  from 1.09% to 0.05% at the geometry above.
- At the overhead knee, ~0.2× overhead buys 99.98% in-deadline delivery with
  HARQ rarely on the critical path. Dropping proactive LDPC repairs reduces
  overhead to ~0.07× at 0.11% residual.
- `gen_retain` bounds sender memory at `gen_retain * m * symbol_len` bytes and
  sets how long a generation stays retransmittable — `gen_retain * stride`
  source symbols after it opens. It must be at least `gen_k.div_ceil(stride)`.

Proactive rates are transport policy, not codec geometry: both peers must agree
on `Config`, but the sender may change `SenderPolicy` freely.

## Feature flags

`default = ["std", "simd"]`

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Forwards `std` support across `fgf`, `gfm`, and `fgraph` |
| `simd` | Yes | Implies `std`; enables runtime-dispatched SIMD kernels via `fgf`, `gfm`, and `fgraph` |
| `simd512` | No | Implies `simd`; forwards opt-in AVX-512 support to `fgf`, `gfm`, and `fgraph` |
| `internals` | No | Exposes `mix_dpc::internals` for benchmarking and experimentation (**unstable**) |

## Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark methodology and measured
surfaces. Run benchmarks on a target compute host under CPU locking and
`ETALE_CORE` pinning with `just bench`.

## Development

```sh
just doctor                   # verify Rust toolchain and helper tools
just test                     # run full test suite (--all-features)
just test tiers               # run across SIMD_BACKEND tiers (v4..scalar)
just validate                 # lint, doc, feature matrix, examples, coverage >=95%
just validate cross           # cross-check aarch64 and wasm32-wasip1 (no_std/simd128)
cargo run --release --example sim_4g
```

`tests/interop.rs` and `tests/packet.rs` pin the wire format: GF(256) arithmetic
against a from-scratch implementation, the Cauchy convention, real repair-symbol
fingerprints, and the header byte layouts. A change that moves them is a
format break, not a refactor.

## Acknowledgements

Thank you to:
- [`catid`](https://github.com/catid)'s [`tonk`](https://github.com/catid/tonk) & [`siamese`](https://github.com/catid/siamese) for the rUDP idea and motivation
- `RFC 6330` RaptorQ for the LDPC + HDPC idea
- `RFC 8680`/`RFC 8681` FECFRAME and Sliding Window Random Linear Codes (SW-RLC) for the sliding window idea and performance benchmark

## License

MIT; see [`LICENSE`](LICENSE).
