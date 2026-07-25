//! Header wire format: pinned byte vectors and round-trip totality.
//!
//! These bytes are a compatibility contract. A change here is a wire-format
//! break, not a refactor.

use mix_dpc::{HEADER_LEN_HDPC, HEADER_LEN_LDPC, HdpcHeader, RepairHeader};

#[test]
fn ldpc_header_layout_is_pinned() {
    let h = RepairHeader {
        repair_index: 0x0102_0304_0506_0708,
        window_base: 0x1112_1314_1516_1718,
        window_span: 0x2122_2324,
    };
    assert_eq!(
        h.to_bytes(),
        [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // repair_index, big-endian
            0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, // window_base
            0x21, 0x22, 0x23, 0x24, // window_span
        ],
        "LDPC repair header layout moved"
    );
}

#[test]
fn hdpc_header_layout_is_pinned() {
    let h = HdpcHeader {
        gen_id: 0x0102_0304_0506_0708,
        repair_local: 0x1112,
    };
    assert_eq!(
        h.to_bytes(),
        [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // gen_id, big-endian
            0x11, 0x12, // repair_local
        ],
        "HDPC repair header layout moved"
    );
}

#[test]
fn header_lengths_are_pinned() {
    assert_eq!(HEADER_LEN_LDPC, 20);
    assert_eq!(HEADER_LEN_HDPC, 10);
}

/// Parsing is total: every bit pattern decodes, and re-encoding reproduces it.
#[test]
fn parsing_is_total_and_round_trips() {
    let mut bytes = [0u8; HEADER_LEN_LDPC];
    for seed in 0..512u32 {
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (seed as usize * 31 + i * 7) as u8;
        }
        assert_eq!(RepairHeader::read(&bytes).to_bytes(), bytes);
    }

    let mut bytes = [0u8; HEADER_LEN_HDPC];
    for seed in 0..512u32 {
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (seed as usize * 17 + i * 5) as u8;
        }
        assert_eq!(HdpcHeader::read(&bytes).to_bytes(), bytes);
    }
}

/// Extreme field values must survive the round trip unclamped.
#[test]
fn boundary_values_round_trip() {
    for h in [
        RepairHeader {
            repair_index: 0,
            window_base: 0,
            window_span: 0,
        },
        RepairHeader {
            repair_index: u64::MAX,
            window_base: u64::MAX,
            window_span: u32::MAX,
        },
    ] {
        assert_eq!(RepairHeader::read(&h.to_bytes()), h);
    }

    for h in [
        HdpcHeader {
            gen_id: 0,
            repair_local: 0,
        },
        HdpcHeader {
            gen_id: u64::MAX,
            repair_local: u16::MAX,
        },
    ] {
        assert_eq!(HdpcHeader::read(&h.to_bytes()), h);
    }
}

/// `write` into a caller-owned buffer must agree with `to_bytes`.
#[test]
fn write_matches_to_bytes() {
    let h = RepairHeader {
        repair_index: 9,
        window_base: 64,
        window_span: 32,
    };
    let mut buf = [0xffu8; HEADER_LEN_LDPC];
    h.write(&mut buf);
    assert_eq!(buf, h.to_bytes());

    let g = HdpcHeader {
        gen_id: 3,
        repair_local: 11,
    };
    let mut buf = [0xffu8; HEADER_LEN_HDPC];
    g.write(&mut buf);
    assert_eq!(buf, g.to_bytes());
}
