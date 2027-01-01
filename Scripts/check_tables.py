#!/usr/bin/env python3
"""Compare SwiftMP3's Layer III tables with independent published implementations.

Usage: python3 Scripts/check_tables.py [--cache DIR]

Downloads pinned revisions of three references and checks every entry of the
Huffman codes, scalefactor bands, slen, pretab, MPEG-2 scalefactor partitions
and analysis window against each one that defines that table:

  dist10   ISO MPEG Audio Software Simulation Group reference encoder,
           distribution 10 (1997), as mirrored by joncampbell123/iso-dist10
  ffmpeg   FFmpeg MP3 decoder tables (libavcodec): 7.1 for the scalefactor tables,
           4.3 for the Huffman codes and window, which 7.1 stores in another form
  minimp3  lieff/minimp3 decoder tables
  libmad   libmad 0.15.1b decoder (scalefactor bands only)

Nothing is copied from the references; the script only reads them to compare.
Known errors in a reference are reported, not hidden.
"""

import argparse
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "Sources", "SwiftMP3")

DIST10 = "https://raw.githubusercontent.com/joncampbell123/iso-dist10/ea3c5ee5fada34e7a53ed1e3fdd447fe11267dca/dist10/lsf/encoder/"
FFMPEG = "https://raw.githubusercontent.com/FFmpeg/FFmpeg/8e12af29d1a3f95c9e952d78354e3c8b1c0431a8/libavcodec/"
MINIMP3 = "https://raw.githubusercontent.com/lieff/minimp3/e73087afd1ffbdb66ae22598d419fee8ec667163/"
FFMPEG7 = "https://raw.githubusercontent.com/FFmpeg/FFmpeg/b08d7969c550a804a59511c7b83f2dd8cc0499b8/libavcodec/"
LIBMAD = "https://raw.githubusercontent.com/markjeee/libmad/c2f96fa4166446ac99449bdf6905f4218fb7d6b5/"

REFERENCES = {
    "dist10/huffcode": DIST10 + "tables/huffcode",
    "dist10/enwindow": DIST10 + "tables/enwindow",
    "dist10/loop.c": DIST10 + "loop.c",
    "dist10/l3bitstream.c": DIST10 + "l3bitstream.c",
    "dist10/mdct.c": DIST10 + "mdct.c",
    "ffmpeg/mpegaudiodectab.h": FFMPEG + "mpegaudiodectab.h",
    "ffmpeg/mpegaudiodsp_data.c": FFMPEG + "mpegaudiodsp_data.c",
    "ffmpeg7/mpegaudiodec_common.c": FFMPEG7 + "mpegaudiodec_common.c",
    "minimp3/minimp3.h": MINIMP3 + "minimp3.h",
    "libmad/layer3.c": LIBMAD + "layer3.c",
}

RATES = [44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000]


def fetch(cache, name):
    path = os.path.join(cache, name.replace("/", "_"))
    if not os.path.exists(path):
        with urllib.request.urlopen(REFERENCES[name]) as r, open(path, "wb") as f:
            f.write(r.read())
    with open(path, encoding="latin-1") as f:
        return f.read()


def ints(text):
    return [int(x, 16) if "x" in x else int(x) for x in re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", text)]


def c_array(text, name):
    """The initializer of the C array `name`, comments removed."""
    m = re.search(r"\b" + re.escape(name) + r"\s*(\[[^=]*\])?\s*=\s*\{", text)
    if not m:
        raise KeyError(name)
    depth, i = 1, m.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    body = text[m.end():i - 1]
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    return re.sub(r"//[^\n]*", "", body)


def cumulative(widths, count):
    out = [0]
    for w in widths[:count]:
        out.append(out[-1] + w)
    return out


# MARK: - SwiftMP3's tables

def read(name):
    with open(os.path.join(SRC, name)) as f:
        return f.read()


def ours():
    tables = read("Tables.swift")
    huff = read("HuffmanTables.swift")
    quant = read("Quantizer.swift")
    filt = read("Filterbank.swift")

    t = {}
    slen = ints(re.search(r"static let slen: \[\(Int, Int\)\] = \[(.*?)\]\n", tables, re.S).group(1))
    t["slen"] = (slen[0::2], slen[1::2])
    t["pretab"] = ints(re.search(r"static let pretab = \[(.*?)\]", tables).group(1))

    bands = {}
    body = re.search(r"private static func bands\(sampleRate: Int\).*?\n  \}\n", tables, re.S).group(0)
    for case in re.finditer(r"(case ([\d_, ]+)|default):\s*return \(\[(.*?)\],\s*\[(.*?)\]\)", body, re.S):
        rates = [int(r.replace("_", "")) for r in re.findall(r"[\d_]+", case.group(2))] if case.group(2) else [44100]
        for rate in rates:
            bands[rate] = (ints(case.group(3)), ints(case.group(4)))
    t["bands"] = bands

    codes, lengths = {}, {}
    for m in re.finditer(r"static let (codes|lengths)(\d+): \[UInt(?:32|8)\] = \[(.*?)\]", huff, re.S):
        (codes if m.group(1) == "codes" else lengths)[int(m.group(2))] = ints(m.group(3))
    t["huffman"] = {n: list(zip(codes[n], lengths[n])) for n in codes}
    t["count1"] = {
        "A": list(zip(ints(re.search(r"count1CodesA: \[UInt32\] = \[(.*?)\]", huff).group(1)),
                      ints(re.search(r"count1LengthsA: \[UInt8\] = \[(.*?)\]", huff).group(1)))),
        "B": list(zip(ints(re.search(r"count1CodesB: \[UInt32\] = \[(.*?)\]", huff).group(1)),
                      ints(re.search(r"count1LengthsB: \[UInt8\] = \[(.*?)\]", huff).group(1)))),
    }
    t["linbits"] = (ints(re.search(r"let linbits16 = \[(.*?)\]", huff).group(1)),
                    ints(re.search(r"let linbits24 = \[(.*?)\]", huff).group(1)))

    groups = re.search(r"static let groups = \[(.*?)\n  \]", quant, re.S).group(1)
    t["partitions"] = ints(groups)

    alias = re.search(r"static let coefficients: \[Double\] = \[(.*?)\]", filt).group(1)
    t["alias"] = [float(x) for x in alias.split(",")]

    window = re.search(r"static let analysisWindow: \[Float\] = \[(.*?)\]", filt, re.S).group(1)
    t["window"] = [float(x) for x in re.findall(r"-?\d+\.\d+", window)]
    return t


# MARK: - Checks

results = []

# Differences where the reference is the outlier: every other reference agrees with us.
KNOWN = {
    ("scalefactor bands 24000 Hz", "dist10"):
        "dist10's encoder has 330; FFmpeg 7.1, minimp3 and libmad have 332 (FFmpeg 4.3 had 330)",
    ("scalefactor bands 16000 Hz", "dist10"):
        "dist10's encoder has 45 for 54 and 248 for 284; FFmpeg, minimp3 and libmad agree with us",
}


def report(table, ref, ok, detail=""):
    known = not ok and (table, ref) in KNOWN
    results.append((table, ref, ok or known, detail))
    mark = "ok  " if ok else ("known" if known else "DIFF")
    print(f"  {mark:<5} {table:<34} vs {ref:<8} {detail}")
    if known:
        print(f"        {KNOWN[(table, ref)]}")


def check_huffman(t, cache):
    # dist10 huffcode: ".table n xlen ylen linbits" then "x y hlen hcod" rows, or ".reference n".
    text = fetch(cache, "dist10/huffcode")
    dist, current, linbits = {}, None, {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.startswith(".table"):
            n, xlen, _, lb = ints(line)
            current = n
            dist[n] = {}
            linbits[n] = lb
        elif line.startswith(".ref"):
            dist[current] = ("ref", ints(line)[0])
        elif current is not None and isinstance(dist[current], dict):
            parts = line.split()
            if len(parts) == 4 and set(parts[3]) <= {"0", "1"}:
                x, y, hlen = int(parts[0]), int(parts[1]), int(parts[2])
                dist[current][(x, y)] = (int(parts[3], 2), hlen)
            elif len(parts) >= 3 and set(parts[-1]) <= {"0", "1"}:
                # count1 tables: "v w x y hlen hcod" or "val hlen hcod"
                vals = [int(p) for p in parts[:-2]]
                idx = sum(v << (len(vals) - 1 - k) for k, v in enumerate(vals)) if len(vals) > 1 else vals[0]
                dist[current][idx] = (int(parts[-1], 2), int(parts[-2]))

    ff = fetch(cache, "ffmpeg/mpegaudiodectab.h")
    for n, entries in sorted(t["huffman"].items()):
        xlen = int(round(len(entries) ** 0.5))
        d = dist.get(n)
        while isinstance(d, tuple):
            d = dist[d[1]]
        mism = [(x, y) for x in range(xlen) for y in range(xlen)
                if d.get((x, y)) != entries[x * xlen + y]]
        report(f"Huffman table {n} ({xlen}x{xlen})", "dist10", not mism,
               f"{len(entries)} codes" + (f", differs at {mism[:4]}" if mism else ""))
        codes = ints(c_array(ff, f"mpa_huffcodes_{n}"))
        bits = ints(c_array(ff, f"mpa_huffbits_{n}"))
        mism = [i for i in range(len(entries)) if (codes[i], bits[i]) != entries[i]]
        report(f"Huffman table {n} ({xlen}x{xlen})", "ffmpeg", not mism and len(codes) == len(entries),
               f"{len(entries)} codes" + (f", differs at {mism[:4]}" if mism else ""))

    quad_codes = ints(c_array(ff, "mpa_quad_codes"))
    quad_bits = ints(c_array(ff, "mpa_quad_bits"))
    for k, name in enumerate("AB"):
        ref = list(zip(quad_codes[16 * k:16 * k + 16], quad_bits[16 * k:16 * k + 16]))
        report(f"count1 table {name}", "ffmpeg", ref == t["count1"][name])
        d = dist.get(32 + k, {})
        report(f"count1 table {name}", "dist10", [d.get(i) for i in range(16)] == t["count1"][name])

    ref16 = [linbits[n] for n in range(16, 24)]
    ref24 = [linbits[n] for n in range(24, 32)]
    report("linbits, tables 16-31", "dist10", (ref16, ref24) == t["linbits"])
    mm = ints(c_array(fetch(cache, "minimp3/minimp3.h"), "g_linbits"))
    report("linbits, tables 16-31", "minimp3", (mm[16:24], mm[24:32]) == t["linbits"])


def check_bands(t, cache):
    loop = fetch(cache, "dist10/loop.c")
    dist_vals = ints(c_array(loop, "sfBandIndex"))
    dist_rates = [22050, 24000, 16000, 44100, 48000, 32000]
    dist = {r: (dist_vals[37 * i:37 * i + 23], dist_vals[37 * i + 23:37 * i + 37]) for i, r in enumerate(dist_rates)}

    ff = fetch(cache, "ffmpeg7/mpegaudiodec_common.c")
    fl = ints(c_array(ff, "ff_band_size_long"))
    fs = ints(c_array(ff, "ff_band_size_short"))
    ffb = {r: (cumulative(fl[22 * i:22 * i + 22], 22), cumulative(fs[13 * i:13 * i + 13], 13)) for i, r in enumerate(RATES)}

    mm = fetch(cache, "minimp3/minimp3.h")
    ml = ints(c_array(mm, "g_scf_long"))
    ms = ints(c_array(mm, "g_scf_short"))
    # minimp3 orders its rows by its own sample-rate code. Rows 0 and 4 are identical
    # (11.025, 12 and 16 kHz share bands), so row 0 stands for 11.025 and 12 kHz.
    mm_order = [11025, 8000, 22050, 24000, 16000, 44100, 48000, 32000]
    mmb = {}
    for i, r in enumerate(mm_order):
        short = ms[40 * i:40 * i + 39]
        mmb[r] = (cumulative(ml[23 * i:23 * i + 22], 22), cumulative(short[0::3], 13))
    mmb[12000] = mmb[11025]

    mad = fetch(cache, "libmad/layer3.c")
    aliases = dict(re.findall(r"#\s*define\s+(sfb_\w+)\s+(sfb_\w+)", mad))

    def mad_table(name):
        while name in aliases:
            name = aliases[name]
        return ints(c_array(mad, name))

    madb = {r: (cumulative(mad_table(f"sfb_{r}_long"), 22), cumulative(mad_table(f"sfb_{r}_short")[0::3], 13))
            for r in RATES}

    for rate in RATES:
        long, short = t["bands"][rate]
        for ref, table in (("dist10", dist), ("ffmpeg", ffb), ("minimp3", mmb), ("libmad", madb)):
            if rate not in table:
                continue
            rl, rs = table[rate]
            dl = [(i, long[i], rl[i]) for i in range(23) if long[i] != rl[i]]
            ds = [(i, short[i], rs[i]) for i in range(14) if short[i] != rs[i]]
            detail = ""
            if dl:
                detail += "long " + ", ".join(f"[{i}] ours {a} ref {b}" for i, a, b in dl)
            if ds:
                detail += (" short " if detail else "short ") + ", ".join(f"[{i}] ours {a} ref {b}" for i, a, b in ds)
            report(f"scalefactor bands {rate} Hz", ref, not dl and not ds, detail)


def check_small(t, cache):
    bit = fetch(cache, "dist10/l3bitstream.c")
    dist_slen = (ints(c_array(bit, "slen1_tab")), ints(c_array(bit, "slen2_tab")))
    report("slen (scalefac_compress)", "dist10", dist_slen == t["slen"])
    ff = fetch(cache, "ffmpeg7/mpegaudiodec_common.c")
    fs = ints(c_array(ff, "ff_slen_table"))
    report("slen (scalefac_compress)", "ffmpeg", (fs[:16], fs[16:]) == t["slen"])
    mm = ints(c_array(fetch(cache, "minimp3/minimp3.h"), "g_scfc_decode"))
    report("slen (scalefac_compress)", "minimp3", ([p >> 2 for p in mm], [p & 3 for p in mm]) == t["slen"])

    loop = fetch(cache, "dist10/loop.c")
    dist_pretab = ints(c_array(loop, "pretab"))
    report("pretab", "dist10", dist_pretab == t["pretab"][:21] and t["pretab"][21] == 0,
           "(dist10 stores 21 bands; band 21 has no scalefactor)")
    fp = ints(c_array(ff, "ff_mpa_pretab"))
    report("pretab", "ffmpeg", fp[22:] == t["pretab"])
    mp = ints(c_array(fetch(cache, "minimp3/minimp3.h"), "g_preamp"))
    report("pretab", "minimp3", [0] * 11 + mp + [0] == t["pretab"])

    # Our partitions cover the three non-intensity tables, long and short blocks.
    dist_nsf = ints(c_array(loop, "nr_of_sfb_block"))
    ff_nsf = ints(c_array(ff, "ff_lsf_nsf_table"))
    want = []
    for table in range(3):
        for block in range(2):
            want += dist_nsf[table * 12 + block * 4:table * 12 + block * 4 + 4]
    report("MPEG-2 scalefactor partitions", "dist10", want == t["partitions"])
    want = []
    for table in range(3):
        for block in range(2):
            want += ff_nsf[table * 12 + block * 4:table * 12 + block * 4 + 4]
    report("MPEG-2 scalefactor partitions", "ffmpeg", want == t["partitions"])


def check_window(t, cache):
    w = t["window"]
    text = fetch(cache, "dist10/enwindow")
    dist = [float(v) for v in re.findall(r"C\[\s*\d+\]\s*=\s*(-?\d+\.\d+)", text)]
    diff = [i for i in range(512) if abs(w[i] - dist[i]) > 5e-10]
    report("analysis window C[0..511]", "dist10", len(w) == 512 and not diff,
           f"{len(w)} coefficients" + (f", differs at {diff[:6]}" if diff else ""))
    # FFmpeg stores the first 257 coefficients as integers scaled by 2^21; the rest
    # follow from the window's symmetry, C[i] = -C[512 - i] (C[i] = C[512 - i] where
    # i is a multiple of 64).
    ff = ints(c_array(fetch(cache, "ffmpeg/mpegaudiodsp_data.c"), "ff_mpa_enwindow"))
    diff = [i for i in range(257) if round(w[i] * 2 ** 21) != ff[i]]
    sym = [i for i in range(257, 512) if round(w[i] * 2 ** 21) != (ff[512 - i] if i % 64 == 0 else -ff[512 - i])]
    report("analysis window C[0..511]", "ffmpeg", not diff and not sym,
           "C[i] * 2^21 for i <= 256, symmetry above" + (f", differs at {(diff + sym)[:6]}" if diff or sym else ""))


def check_alias(t, cache):
    floats = lambda text: [float(x) for x in re.findall(r"-?\d*\.\d+", text)]
    report("alias reduction c[0..7]", "dist10", floats(c_array(fetch(cache, "dist10/mdct.c"), "c")) == t["alias"])
    report("alias reduction c[0..7]", "ffmpeg", floats(c_array(fetch(cache, "ffmpeg/mpegaudiodectab.h"), "ci_table")) == t["alias"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default=os.path.join(ROOT, ".build", "table-references"))
    args = parser.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    t = ours()
    print("Huffman codes (11172-3 Table B.7)")
    check_huffman(t, args.cache)
    print("Scalefactor bands (11172-3 Table B.8, 13818-3 Table B.2)")
    check_bands(t, args.cache)
    print("slen, pretab, MPEG-2 partitions")
    check_small(t, args.cache)
    print("Analysis window (11172-3 Table C.1)")
    check_window(t, args.cache)
    print("Alias reduction coefficients (11172-3 Table B.9)")
    check_alias(t, args.cache)
    failed = [r for r in results if not r[2]]
    print(f"\n{len(results) - len(failed)} of {len(results)} comparisons match or differ only by a known reference error.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
