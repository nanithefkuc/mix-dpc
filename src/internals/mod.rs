//! The codec's internal layers.
//!
//! Everything here is an implementation detail: the sparse LDPC layer, the
//! dense HDPC layer, and the GF(256) symbol kernels. The
//! module is only reachable with the `internals` feature enabled, so
//! benchmarks and experiments can measure the layers in isolation.
//!
//! **Nothing here is stable.** These items change shape without notice; only
//! the crate root and the [`codec`](crate::codec), [`error`](crate::error),
//! [`packet`](crate::packet), [`rng`](crate::rng), and [`stream`](crate::stream)
//! modules carry a compatibility promise.

pub mod hdpc;
pub mod ldpc;
pub mod symbol;
