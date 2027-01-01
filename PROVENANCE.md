# Table provenance

SwiftMP3 contains a handful of fixed numerical tables. Most are part of the MP3 format
itself: every decoder has the same values built in, so an encoder has to use them exactly.
This file records, for each table:

- **Defined by**: where the values are specified.
- **Entered**: the commit that added them, and what the history says about how. Where the
  history doesn't say, this file says so.
- **Checked**: what the values have been compared with. `Scripts/check_tables.py` repeats
  every comparison below against pinned revisions of the references.

The printed standards (ISO/IEC 11172-3:1993 and 13818-3:1998) have not been compared entry
by entry. The checks use four independent published implementations instead:

| Reference | What it is | License |
|---|---|---|
| dist10 | ISO MPEG Audio Software Simulation Group reference encoder, distribution 10 (1997) | No license grant in the distribution |
| FFmpeg | libavcodec MP3 decoder, 4.3 and 7.1 | LGPL 2.1+ |
| minimp3 | lieff/minimp3 decoder | CC0 |
| libmad | libmad 0.15.1b decoder | GPL 2+ |

The script only reads these to compare; nothing in SwiftMP3 is copied from them.

## Tables defined by the standards

### Huffman codes

- **Defined by**: ISO/IEC 11172-3 Annex B, Table B.7 (MPEG-2 uses the same tables).
- **Where**: `HuffmanTables.swift`: big-values tables 1-15, 16 and 24 (with the linbits
  of tables 16-31) and count1 tables A and B.
- **Entered**: 8a9ae7a, "Rewrite encoder core for correct, higher quality output"
  (October 2026), written with AI coding assistance. The commit doesn't record a
  transcription source.
- **Checked**: every code and length equals dist10's `huffcode` table and FFmpeg 4.3's
  `mpa_huffcodes`/`mpa_huffbits`; linbits also equal minimp3's. The decode tests play the
  encoder's output through ffmpeg or AVFoundation at every supported rate.

### Scalefactor bands

- **Defined by**: 11172-3 Table B.8 (32, 44.1 and 48 kHz) and 13818-3 Table B.2 (16,
  22.05 and 24 kHz).
- **Not in any standard**: 8, 11.025 and 12 kHz. MPEG-2.5 is a Fraunhofer extension that
  ISO never published. The tables here are the de facto ones decoders share; libmad
  describes its copy as "derived from public sources".
- **Where**: `StreamFormat.bands(sampleRate:)` in `Tables.swift`.
- **Entered**: MPEG-1 in 8a9ae7a, MPEG-2 and 2.5 in b8d0fa7, "Add MPEG-2/2.5, gapless
  info, option validation, more input types" (October 2026).
- **Checked**: long and short bands at all nine rates equal FFmpeg 7.1, minimp3 and libmad.
  dist10 (which has no MPEG-2.5) agrees except for two of its own errors:
  - 24 kHz, long band 18: dist10 and FFmpeg up to 4.3 start it at line 330. FFmpeg 7.1,
    minimp3, libmad and SwiftMP3 use 332.
  - 16 kHz, long bands 8 and 17: dist10's encoder has 45 and 248 where every decoder has
    54 and 284.

### slen

- **Defined by**: 11172-3, the `scalefac_compress` to `(slen1, slen2)` mapping.
- **Where**: `MPEG.slen` in `Tables.swift`.
- **Entered**: 8a9ae7a.
- **Checked**: equals dist10, FFmpeg 7.1 and minimp3.

### pretab

- **Defined by**: 11172-3 Table B.6 (pre-emphasis).
- **Where**: `MPEG.pretab` in `Tables.swift`.
- **Entered**: 8a9ae7a.
- **Checked**: equals dist10, FFmpeg 7.1 and minimp3.

### MPEG-2 scalefactor partitions

- **Defined by**: 13818-3, the `nr_of_sfb` partitions and the nine-bit `scalefac_compress`
  coding.
- **Where**: `LSFScalefactors` in `Quantizer.swift`. Only the three partition tables
  without intensity stereo are present, since the encoder uses intensity stereo only in
  MPEG-1.
- **Entered**: b8d0fa7.
- **Checked**: the partition sizes equal dist10 and FFmpeg 7.1. The `scalefac_compress`
  packing and the per-partition `slen` limits aren't compared by the script; the decode
  tests at 16 to 24 kHz exercise them.

### Analysis window

- **Defined by**: 11172-3 Table C.1 (the 512 coefficients `C[i]`).
- **Where**: `analysisWindow` in `Filterbank.swift`.
- **Entered**: the first commit, c33793f (February 2026), with the comment "Source:
  ISO/IEC 11172-3:1993 Table 3-C.1", and carried unchanged into the October rewrite. The
  history doesn't record how it was typed in.
- **Checked**: all 512 values equal dist10's `enwindow` to the nine printed decimals, and
  equal FFmpeg's integer window (`C[i] * 2^21`) for every entry.

### Alias reduction coefficients

- **Defined by**: 11172-3 Table B.9.
- **Where**: `coefficients` in `Filterbank.swift`.
- **Checked**: equal dist10 and FFmpeg 4.3.

### Header fields

The sample rate and bitrate lists in `MPEGVersion` are the header's index tables from
11172-3 and 13818-3, plus the MPEG-2.5 rates. They're exercised by every decode test.

## Computed, not tabulated

These come from formulas at run time, not stored tables: the MDCT block windows (sine
windows), the filterbank and MDCT cosine matrices, the quantizer's `x^(4/3)` and step
tables, the hearing threshold (Terhardt), the Bark scale (Zwicker and Terhardt), the spreading
function (Schroeder), the BS.1770 loudness filters, and the resampler's Kaiser window.

## Encoder choices

These aren't part of the format. Decoders read whatever the encoder chose from the side
information, so the values are SwiftMP3's own.

### Default region split

When the encoder doesn't search for the best big-values region split (quality 6 to 9, and
as the first guess while it searches for a global gain), it uses `MPEG.defaultRegions`:
region 0 covers the first 36% of the big-values bands and region 1 runs to 74% of them,
rounded to whole bands.

The two fractions were measured. `RegionSplitTests.measureRegionFractions` encodes a
folder of WAV files in ten settings (44.1 kHz at 64, 128 and 192 kbps and VBR, 48 kHz at
128, 32 kHz at 96, 22.05 kHz at 48, and mono at 16, 11.025 and 8 kHz), records the
Huffman bits of every split for every long-block granule, and picks the fractions, on a
0.01 grid, that minimize the total. On the 15 listening clips (TCD clips from Google's
ViSQOL test data and four Creative Commons clips from librosa's example data; not in this
repository), over 409,092 granules:

| Split | Big-values Huffman bits | Over the best split for each granule |
|---|---|---|
| Best split for each granule | 277,908,294 | — |
| 36% / 74% rule | 283,434,712 | +1.99% |
| Previous table | 283,591,142 | +2.04% |

The previous table, used until this rule replaced it, was the `subdv_table` of the ISO
reference encoder (dist10 `loop.c`), which LAME also carries. It was entered in 8a9ae7a
without a recorded source. Encodes at quality 0 to 5 search every split before writing, so
the change shows mainly at quality 6 to 9. On the same clips, VBR files at quality 7 are
0.1% smaller, and at quality 5 they differ by 0.001%.

### Other tuning

The psychoacoustic model, bit allocation, lowpass curve, intensity-stereo start frequency
and quantizer heuristics are SwiftMP3's own code and tuning, measured against ViSQOL and
noise-to-mask ratios as the commit history describes.

### LAME tag

The Info/Xing frame carries a LAME-format tag so players can read the encoder delay,
padding and ReplayGain. Its version string is `LAMESwMP3` because some decoders, FFmpeg
among them, read the delay and padding only when the string starts with `LAME`, `Lavf` or
`Lavc`. The tag's layout follows the public format description; no LAME code is involved.
