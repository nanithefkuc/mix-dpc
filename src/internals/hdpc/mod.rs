//! Dense HDPC Cauchy encoder and progressive decoder row store.

mod encoder;
mod store;

#[cfg_attr(not(feature = "internals"), allow(unused_imports))]
pub use encoder::{GenLayout, HdpcEncoder, min_gen_retain};
#[allow(unused_imports)]
pub(crate) use encoder::{check_hdpc, hdpc_coeff};
#[cfg_attr(not(feature = "internals"), allow(unused_imports))]
pub use store::{HdpcRow, HdpcRowStore};
