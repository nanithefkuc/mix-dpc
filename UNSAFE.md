# `mix-dpc` Unsafe Residue Ledger

The `mix-dpc` library target (`src/lib.rs`) carries `#![forbid(unsafe_code)]`
and contains **zero** `unsafe` code.

The only `unsafe` items in this repository live in the isolated
counting-allocator test harness (`tests/zero_alloc.rs`), where each item
carries per-item `#[allow(unsafe_code)]` and an adjacent `SINCE–THUS` safety
proof (`RULES.md` `K1`, `A4`):

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `Counting` (`#[global_allocator] static ALLOC: Counting`, `GlobalAlloc` impl: `alloc`, `dealloc`, `realloc`) | Integration-test allocation counter updating an atomic `AtomicUsize` (`ALLOCS` with `Ordering::Relaxed`) and delegating unchanged layouts and pointers to `std::alloc::System` (`ALLOCATION CONTRACT`, `THREAD SAFETY & UNWINDING`, `MEMORY VALIDITY`). |
