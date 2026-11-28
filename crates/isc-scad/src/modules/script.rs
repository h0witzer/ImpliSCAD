//! What `text()` prints for its script and direction: FreetypeRenderer::Params::
//! detect_properties (src/core/FreetypeRenderer.cc), with the HarfBuzz calls it makes
//! (hb_script_from_string, hb_unicode_script, hb_script_get_horizontal_direction,
//! hb_direction_from_string) translated.
//!
//! The Unicode Script property is read from a table of the blocks in common use, not the
//! full Unicode Character Database: letters of the scripts listed in `RANGES` get their
//! script, the punctuation, symbol and digit blocks are Common, the combining-mark blocks
//! Inherited, and anything else Unknown (which detection ignores, as it ignores Common).
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

/// A script as its ISO 15924 tag (HarfBuzz's hb_script_t); `INVALID` is HB_SCRIPT_INVALID.
pub type Script = [u8; 4];

pub const INVALID: Script = [0; 4];
const COMMON: Script = *b"Zyyy";
const INHERITED: Script = *b"Zinh";
const UNKNOWN: Script = *b"Zzzz";

/// Code point ranges (inclusive) and their scripts, sorted, not overlapping.
const RANGES: &[(u32, u32, &[u8; 4])] = &[
    (0x0000, 0x0040, b"Zyyy"),
    (0x0041, 0x005A, b"Latn"),
    (0x005B, 0x0060, b"Zyyy"),
    (0x0061, 0x007A, b"Latn"),
    (0x007B, 0x00A9, b"Zyyy"),
    (0x00AA, 0x00AA, b"Latn"),
    (0x00AB, 0x00B9, b"Zyyy"),
    (0x00BA, 0x00BA, b"Latn"),
    (0x00BB, 0x00BF, b"Zyyy"),
    (0x00C0, 0x00D6, b"Latn"),
    (0x00D7, 0x00D7, b"Zyyy"),
    (0x00D8, 0x00F6, b"Latn"),
    (0x00F7, 0x00F7, b"Zyyy"),
    (0x00F8, 0x02B8, b"Latn"),
    (0x02B9, 0x02DF, b"Zyyy"),
    (0x02E0, 0x02E4, b"Latn"),
    (0x02E5, 0x02FF, b"Zyyy"),
    (0x0300, 0x036F, b"Zinh"),
    (0x0370, 0x0373, b"Grek"),
    (0x0374, 0x0374, b"Zyyy"),
    (0x0375, 0x037D, b"Grek"),
    (0x037E, 0x037E, b"Zyyy"),
    (0x037F, 0x0384, b"Grek"),
    (0x0385, 0x0385, b"Zyyy"),
    (0x0386, 0x0386, b"Grek"),
    (0x0387, 0x0387, b"Zyyy"),
    (0x0388, 0x03E1, b"Grek"),
    (0x03E2, 0x03EF, b"Copt"),
    (0x03F0, 0x03FF, b"Grek"),
    (0x0400, 0x0484, b"Cyrl"),
    (0x0485, 0x0486, b"Zinh"),
    (0x0487, 0x052F, b"Cyrl"),
    (0x0531, 0x058F, b"Armn"),
    (0x0591, 0x05FF, b"Hebr"),
    (0x0600, 0x0604, b"Arab"),
    (0x0605, 0x0605, b"Zyyy"),
    (0x0606, 0x060B, b"Arab"),
    (0x060C, 0x060C, b"Zyyy"),
    (0x060D, 0x061A, b"Arab"),
    (0x061B, 0x061B, b"Zyyy"),
    (0x061C, 0x061E, b"Arab"),
    (0x061F, 0x061F, b"Zyyy"),
    (0x0620, 0x063F, b"Arab"),
    (0x0640, 0x0640, b"Zyyy"),
    (0x0641, 0x064A, b"Arab"),
    (0x064B, 0x0655, b"Zinh"),
    (0x0656, 0x066F, b"Arab"),
    (0x0670, 0x0670, b"Zinh"),
    (0x0671, 0x06DC, b"Arab"),
    (0x06DD, 0x06DD, b"Zyyy"),
    (0x06DE, 0x06FF, b"Arab"),
    (0x0700, 0x074F, b"Syrc"),
    (0x0750, 0x077F, b"Arab"),
    (0x0780, 0x07BF, b"Thaa"),
    (0x07C0, 0x07FF, b"Nkoo"),
    (0x0800, 0x083F, b"Samr"),
    (0x0840, 0x085F, b"Mand"),
    (0x0860, 0x086F, b"Syrc"),
    (0x0870, 0x08FF, b"Arab"),
    (0x0900, 0x0950, b"Deva"),
    (0x0951, 0x0954, b"Zinh"),
    (0x0955, 0x0963, b"Deva"),
    (0x0964, 0x0965, b"Zyyy"),
    (0x0966, 0x097F, b"Deva"),
    (0x0980, 0x09FF, b"Beng"),
    (0x0A00, 0x0A7F, b"Guru"),
    (0x0A80, 0x0AFF, b"Gujr"),
    (0x0B00, 0x0B7F, b"Orya"),
    (0x0B80, 0x0BFF, b"Taml"),
    (0x0C00, 0x0C7F, b"Telu"),
    (0x0C80, 0x0CFF, b"Knda"),
    (0x0D00, 0x0D7F, b"Mlym"),
    (0x0D80, 0x0DFF, b"Sinh"),
    (0x0E00, 0x0E3E, b"Thai"),
    (0x0E3F, 0x0E3F, b"Zyyy"),
    (0x0E40, 0x0E7F, b"Thai"),
    (0x0E80, 0x0EFF, b"Laoo"),
    (0x0F00, 0x0FD4, b"Tibt"),
    (0x0FD5, 0x0FD8, b"Zyyy"),
    (0x0FD9, 0x0FFF, b"Tibt"),
    (0x1000, 0x109F, b"Mymr"),
    (0x10A0, 0x10FA, b"Geor"),
    (0x10FB, 0x10FB, b"Zyyy"),
    (0x10FC, 0x10FF, b"Geor"),
    (0x1100, 0x11FF, b"Hang"),
    (0x1200, 0x139F, b"Ethi"),
    (0x13A0, 0x13FF, b"Cher"),
    (0x1400, 0x167F, b"Cans"),
    (0x1680, 0x169F, b"Ogam"),
    (0x16A0, 0x16EA, b"Runr"),
    (0x16EB, 0x16ED, b"Zyyy"),
    (0x16EE, 0x16FF, b"Runr"),
    (0x1700, 0x171F, b"Tglg"),
    (0x1780, 0x17FF, b"Khmr"),
    (0x1800, 0x1801, b"Mong"),
    (0x1802, 0x1803, b"Zyyy"),
    (0x1804, 0x1804, b"Mong"),
    (0x1805, 0x1805, b"Zyyy"),
    (0x1806, 0x18AF, b"Mong"),
    (0x1950, 0x197F, b"Tale"),
    (0x19E0, 0x19FF, b"Khmr"),
    (0x1AB0, 0x1AFF, b"Zinh"),
    (0x1B00, 0x1B7F, b"Bali"),
    (0x1C80, 0x1C8F, b"Cyrl"),
    (0x1C90, 0x1CBF, b"Geor"),
    (0x1D00, 0x1D25, b"Latn"),
    (0x1D26, 0x1D2A, b"Grek"),
    (0x1D2B, 0x1D2B, b"Cyrl"),
    (0x1D2C, 0x1D5C, b"Latn"),
    (0x1D5D, 0x1D61, b"Grek"),
    (0x1D62, 0x1D65, b"Latn"),
    (0x1D66, 0x1D6A, b"Grek"),
    (0x1D6B, 0x1D77, b"Latn"),
    (0x1D78, 0x1D78, b"Cyrl"),
    (0x1D79, 0x1DBE, b"Latn"),
    (0x1DBF, 0x1DBF, b"Grek"),
    (0x1DC0, 0x1DFF, b"Zinh"),
    (0x1E00, 0x1EFF, b"Latn"),
    (0x1F00, 0x1FFF, b"Grek"),
    (0x2000, 0x200B, b"Zyyy"),
    (0x200C, 0x200D, b"Zinh"),
    (0x200E, 0x2070, b"Zyyy"),
    (0x2071, 0x2071, b"Latn"),
    (0x2072, 0x207E, b"Zyyy"),
    (0x207F, 0x207F, b"Latn"),
    (0x2080, 0x208F, b"Zyyy"),
    (0x2090, 0x209C, b"Latn"),
    (0x209D, 0x20CF, b"Zyyy"),
    (0x20D0, 0x20FF, b"Zinh"),
    (0x2100, 0x2125, b"Zyyy"),
    (0x2126, 0x2126, b"Grek"),
    (0x2127, 0x2129, b"Zyyy"),
    (0x212A, 0x212B, b"Latn"),
    (0x212C, 0x2131, b"Zyyy"),
    (0x2132, 0x2132, b"Latn"),
    (0x2133, 0x214D, b"Zyyy"),
    (0x214E, 0x214E, b"Latn"),
    (0x214F, 0x215F, b"Zyyy"),
    (0x2160, 0x2188, b"Latn"),
    (0x2189, 0x27FF, b"Zyyy"),
    (0x2800, 0x28FF, b"Brai"),
    (0x2900, 0x2BFF, b"Zyyy"),
    (0x2C00, 0x2C5F, b"Glag"),
    (0x2C60, 0x2C7F, b"Latn"),
    (0x2C80, 0x2CFF, b"Copt"),
    (0x2D00, 0x2D2F, b"Geor"),
    (0x2D30, 0x2D7F, b"Tfng"),
    (0x2D80, 0x2DDF, b"Ethi"),
    (0x2DE0, 0x2DFF, b"Cyrl"),
    (0x2E00, 0x2E7F, b"Zyyy"),
    (0x2E80, 0x2FDF, b"Hani"),
    (0x2FF0, 0x3004, b"Zyyy"),
    (0x3005, 0x3005, b"Hani"),
    (0x3006, 0x3006, b"Zyyy"),
    (0x3007, 0x3007, b"Hani"),
    (0x3008, 0x3020, b"Zyyy"),
    (0x3021, 0x3029, b"Hani"),
    (0x302A, 0x302D, b"Zinh"),
    (0x302E, 0x302F, b"Hang"),
    (0x3030, 0x3037, b"Zyyy"),
    (0x3038, 0x303B, b"Hani"),
    (0x303C, 0x303F, b"Zyyy"),
    (0x3041, 0x3096, b"Hira"),
    (0x3099, 0x309A, b"Zinh"),
    (0x309B, 0x309C, b"Zyyy"),
    (0x309D, 0x309F, b"Hira"),
    (0x30A0, 0x30A0, b"Zyyy"),
    (0x30A1, 0x30FA, b"Kana"),
    (0x30FB, 0x30FC, b"Zyyy"),
    (0x30FD, 0x30FF, b"Kana"),
    (0x3105, 0x312F, b"Bopo"),
    (0x3131, 0x318E, b"Hang"),
    (0x3190, 0x319F, b"Zyyy"),
    (0x31A0, 0x31BF, b"Bopo"),
    (0x31C0, 0x31EF, b"Zyyy"),
    (0x31F0, 0x31FF, b"Kana"),
    (0x3200, 0x321E, b"Hang"),
    (0x3220, 0x325F, b"Zyyy"),
    (0x3260, 0x327E, b"Hang"),
    (0x327F, 0x32CF, b"Zyyy"),
    (0x32D0, 0x32FE, b"Kana"),
    (0x32FF, 0x32FF, b"Zyyy"),
    (0x3300, 0x3357, b"Kana"),
    (0x3358, 0x33FF, b"Zyyy"),
    (0x3400, 0x4DBF, b"Hani"),
    (0x4DC0, 0x4DFF, b"Zyyy"),
    (0x4E00, 0x9FFF, b"Hani"),
    (0xA000, 0xA4CF, b"Yiii"),
    (0xA640, 0xA69F, b"Cyrl"),
    (0xA700, 0xA721, b"Zyyy"),
    (0xA722, 0xA787, b"Latn"),
    (0xA788, 0xA78A, b"Zyyy"),
    (0xA78B, 0xA7FF, b"Latn"),
    (0xA830, 0xA83F, b"Zyyy"),
    (0xA960, 0xA97F, b"Hang"),
    (0xAB30, 0xAB5A, b"Latn"),
    (0xAB5B, 0xAB5B, b"Zyyy"),
    (0xAB5C, 0xAB64, b"Latn"),
    (0xAB65, 0xAB65, b"Grek"),
    (0xAB66, 0xAB69, b"Latn"),
    (0xAB6A, 0xAB6B, b"Zyyy"),
    (0xAC00, 0xD7FF, b"Hang"),
    (0xF900, 0xFAFF, b"Hani"),
    (0xFB00, 0xFB06, b"Latn"),
    (0xFB13, 0xFB17, b"Armn"),
    (0xFB1D, 0xFB4F, b"Hebr"),
    (0xFB50, 0xFD3D, b"Arab"),
    (0xFD3E, 0xFD3F, b"Zyyy"),
    (0xFD40, 0xFDFF, b"Arab"),
    (0xFE00, 0xFE0F, b"Zinh"),
    (0xFE10, 0xFE1F, b"Zyyy"),
    (0xFE20, 0xFE2D, b"Zinh"),
    (0xFE2E, 0xFE2F, b"Cyrl"),
    (0xFE30, 0xFE6F, b"Zyyy"),
    (0xFE70, 0xFEFE, b"Arab"),
    (0xFEFF, 0xFF20, b"Zyyy"),
    (0xFF21, 0xFF3A, b"Latn"),
    (0xFF3B, 0xFF40, b"Zyyy"),
    (0xFF41, 0xFF5A, b"Latn"),
    (0xFF5B, 0xFF65, b"Zyyy"),
    (0xFF66, 0xFF6F, b"Kana"),
    (0xFF70, 0xFF70, b"Zyyy"),
    (0xFF71, 0xFF9D, b"Kana"),
    (0xFF9E, 0xFF9F, b"Zyyy"),
    (0xFFA0, 0xFFDC, b"Hang"),
    (0xFFE0, 0xFFFD, b"Zyyy"),
    (0x1D000, 0x1D166, b"Zyyy"),
    (0x1D167, 0x1D169, b"Zinh"),
    (0x1D16A, 0x1D17A, b"Zyyy"),
    (0x1D17B, 0x1D182, b"Zinh"),
    (0x1D183, 0x1D184, b"Zyyy"),
    (0x1D185, 0x1D18B, b"Zinh"),
    (0x1D18C, 0x1D1A9, b"Zyyy"),
    (0x1D1AA, 0x1D1AD, b"Zinh"),
    (0x1D1AE, 0x1D7FF, b"Zyyy"),
    (0x1E900, 0x1E95F, b"Adlm"),
    (0x1F000, 0x1FAFF, b"Zyyy"),
    (0x20000, 0x3134F, b"Hani"),
    (0xE0001, 0xE007F, b"Zyyy"),
    (0xE0100, 0xE01EF, b"Zinh"),
];

/// The Unicode Script of `c` (hb_unicode_script), from the table above.
fn unicode_script(c: char) -> Script {
    let c = c as u32;
    match RANGES.binary_search_by(|&(lo, hi, _)| {
        if hi < c {
            std::cmp::Ordering::Less
        } else if lo > c {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(i) => *RANGES[i].2,
        Err(_) => UNKNOWN,
    }
}

/// A script named by the user (hb_script_from_string): the first four bytes padded with
/// spaces, case-normalized, with HarfBuzz's aliases; Unknown where that is not a tag of four
/// letters, invalid where empty.
pub fn script_from_string(s: &str) -> Script {
    let b = s.as_bytes();
    if b.is_empty() || b[0] == 0 {
        return INVALID;
    }
    let mut tag = [b' '; 4];
    for (i, t) in tag.iter_mut().enumerate() {
        match b.get(i) {
            Some(&c) if c != 0 => *t = c,
            _ => break,
        }
    }
    let mut t = u32::from_be_bytes(tag);
    t = (t & 0xDFDF_DFDF) | 0x0020_2020;
    match &t.to_be_bytes() {
        b"Qaai" => *b"Zinh",
        b"Qaac" => *b"Copt",
        b"Geok" => *b"Geor",
        b"Syre" | b"Syrj" | b"Syrn" => *b"Syrc",
        x => {
            if u32::from_be_bytes(*x) & 0xE0E0_E0E0 == 0x4060_6060 {
                *x
            } else {
                UNKNOWN
            }
        }
    }
}

fn is_ignored(s: Script) -> bool {
    s == COMMON || s == INHERITED || s == UNKNOWN || s == INVALID
}

/// FreetypeRenderer::Params::detect_script: the user's script where it names one, else the
/// one script of the text's letters (Unknown where they mix scripts).
fn detect_script(user: &str, text: &str) -> Script {
    let s = script_from_string(user);
    if s != INVALID {
        return s;
    }
    let mut found = INVALID;
    for c in text.chars() {
        let s = unicode_script(c);
        if !is_ignored(s) {
            if found == INVALID {
                found = s;
            } else if found != s && found != UNKNOWN {
                found = UNKNOWN;
            }
        }
    }
    found
}

/// hb_script_get_horizontal_direction: "rtl" for the right-to-left scripts, None for the
/// scripts written either way, "ltr" for the rest.
fn horizontal_direction(s: Script) -> Option<&'static str> {
    const RTL: [&[u8; 4]; 35] = [
        b"Arab", b"Hebr", b"Syrc", b"Thaa", b"Cprt", b"Khar", b"Phnx", b"Nkoo", b"Lydi", b"Avst", b"Armi", b"Phli", b"Prti", b"Sarb", b"Orkh", b"Samr", b"Mand", b"Merc",
        b"Mero", b"Mani", b"Mend", b"Nbat", b"Narb", b"Palm", b"Phlp", b"Hatr", b"Adlm", b"Rohg", b"Sogo", b"Sogd", b"Elym", b"Chrs", b"Yezi", b"Ougr", b"Gara",
    ];
    const EITHER: [&[u8; 4]; 4] = [b"Hung", b"Ital", b"Runr", b"Tfng"];
    if RTL.contains(&&s) {
        Some("rtl")
    } else if EITHER.contains(&&s) {
        None
    } else {
        Some("ltr")
    }
}

/// hb_direction_from_string then hb_direction_to_string: the direction its first letter
/// names, None where it names none.
fn direction_from_string(s: &str) -> Option<&'static str> {
    match s.as_bytes().first()?.to_ascii_lowercase() {
        b'l' => Some("ltr"),
        b'r' => Some("rtl"),
        b't' => Some("ttb"),
        b'b' => Some("btt"),
        _ => None,
    }
}

/// detect_properties: the script and direction `text()` prints, given the user's `script`
/// and `direction` arguments ("" where absent).
pub fn detect(text: &str, script: &str, direction: &str) -> (String, String) {
    let s = detect_script(script, text);
    let script = if is_ignored(s) { script.to_string() } else { String::from_utf8_lossy(&s).into_owned() };
    let dir = direction_from_string(direction).or_else(|| horizontal_direction(s)).unwrap_or("ltr");
    (script, dir.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_sorted() {
        for w in RANGES.windows(2) {
            assert!(w[0].0 <= w[0].1 && w[0].1 < w[1].0, "{:x}", w[1].0);
        }
    }

    #[test]
    fn scripts_are_detected() {
        assert_eq!(detect("hello", "", ""), ("Latn".into(), "ltr".into()));
        assert_eq!(detect("123", "", ""), ("".into(), "ltr".into()));
        assert_eq!(detect("abc", "ab", ""), ("ab".into(), "ltr".into()));
        assert_eq!(detect("abc", "latin", ""), ("Lati".into(), "ltr".into()));
        assert_eq!(detect("abc", "ARAB", ""), ("Arab".into(), "rtl".into()));
        assert_eq!(detect("abc", "", "TTB"), ("Latn".into(), "ttb".into()));
        assert_eq!(detect("\u{645}\u{631}", "", ""), ("Arab".into(), "rtl".into()));
        assert_eq!(detect("a\u{3b1}", "", ""), ("".into(), "ltr".into()));
    }
}
