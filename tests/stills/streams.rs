//! Splits the conformance streams into temporal units.

const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_TEMPORAL_DELIMITER: u8 = 2;

/// Reads a LEB128 number and returns it with the bytes behind it.
fn leb128(data: &[u8]) -> (usize, &[u8]) {
    // Eight groups of 7 bits, which a `usize` of 32 bits does not hold.
    let mut value = 0;
    for (i, &byte) in data.iter().enumerate().take(8) {
        value |= u64::from(byte & 0x7f) << (7 * i);
        if byte & 0x80 == 0 {
            return (value.try_into().unwrap(), &data[i + 1..]);
        }
    }
    panic!("malformed LEB128 number in a test stream");
}

fn put_leb128(mut value: usize, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Splits data in the low-overhead format into `(type, OBU)`.
fn obus(mut data: &[u8]) -> Vec<(u8, &[u8])> {
    let mut obus = Vec::new();
    while !data.is_empty() {
        let header = 1 + usize::from(data[0] >> 2 & 1);
        let len = if data[0] & 2 != 0 {
            let (payload, rest) = leb128(&data[header..]);
            data.len() - rest.len() + payload
        } else {
            data.len()
        };
        let (obu, rest) = data.split_at(len);
        obus.push((obu[0] >> 3 & 15, obu));
        data = rest;
    }
    obus
}

fn ivf(data: &[u8]) -> Vec<Vec<u8>> {
    let mut data = &data[usize::from(u16::from_le_bytes([data[6], data[7]]))..];
    let mut units = Vec::new();
    while data.len() >= 12 {
        let len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
        units.push(data[12..12 + len].to_vec());
        data = &data[12 + len..];
    }
    units
}

fn section5(data: &[u8]) -> Vec<Vec<u8>> {
    let mut units: Vec<Vec<u8>> = Vec::new();
    for (kind, obu) in obus(data) {
        if kind == OBU_TEMPORAL_DELIMITER {
            units.push(Vec::new());
        }
        units.last_mut().unwrap().extend_from_slice(obu);
    }
    units
}

/// Rewrites the length-delimited format of the specification's Annex B, in
/// which OBUs need not carry their size, into the low-overhead format.
fn annex_b(mut data: &[u8]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    while !data.is_empty() {
        let (len, rest) = leb128(data);
        let (mut unit, rest) = rest.split_at(len);
        data = rest;
        let mut out = Vec::new();
        while !unit.is_empty() {
            let (len, rest) = leb128(unit);
            let (mut frame, rest) = rest.split_at(len);
            unit = rest;
            while !frame.is_empty() {
                let (len, rest) = leb128(frame);
                let (obu, rest) = rest.split_at(len);
                frame = rest;
                if obu[0] & 2 != 0 {
                    out.extend_from_slice(obu);
                } else {
                    let (header, payload) = obu.split_at(1 + usize::from(obu[0] >> 2 & 1));
                    out.push(header[0] | 2);
                    out.extend_from_slice(&header[1..]);
                    put_leb128(payload.len(), &mut out);
                    out.extend_from_slice(payload);
                }
            }
        }
        units.push(out);
    }
    units
}

/// The temporal units of a stream, each one decodable on its own if its
/// frames are: it starts with the last sequence header of the units before it.
pub fn temporal_units(path: &str, data: &[u8]) -> Vec<Vec<u8>> {
    let units = if path.ends_with(".ivf") {
        ivf(data)
    } else if path.ends_with("section5.obu") {
        section5(data)
    } else {
        annex_b(data)
    };
    let mut sequence_header = Vec::new();
    units
        .into_iter()
        .map(|unit| {
            let standalone = [&sequence_header[..], &unit[..]].concat();
            if let Some((_, obu)) = obus(&unit)
                .into_iter()
                .filter(|&(kind, _)| kind == OBU_SEQUENCE_HEADER)
                .last()
            {
                sequence_header = obu.to_vec();
            }
            standalone
        })
        .collect()
}
