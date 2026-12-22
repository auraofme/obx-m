#!/usr/bin/env python3
"""Change an MP4's audio layout by redeclaring its last N frames as a 'side CPE'.

The earlier LFE+LFE2 method overwrote the final frames with 'silent dummies'.
This method is different. It leaves the 'real stereo data (CPE)' of the final
frames untouched and only prepends a PCE header, redeclaring those frames as
the 'side' group instead of 'front'. As a result:

  · The channel layout of the final frames 'changes midway' from stereo to
    (non-standard 2-channel).
  · ffmpeg's default re-encode and -ac 2 stop with "Channel layout change is
    not supported" (= ordinary commands are blocked).
  · The audio samples are preserved, so there are no decode errors (better
    than the silent-dummy method).

Known workarounds (= what this patch cannot stop): explicitly setting the
output layout with -af channelmap or -af aresample gets through. In other
words, this is not full protection; it only 'trips up naive default commands
once'. Trimming a little off the end (-c copy -t) also undoes it.

Usage:
    python aac_tail_sidecpe.py input.mp4 output.mp4
    python aac_tail_sidecpe.py input.mp4 output.mp4 -n 8
    python aac_tail_sidecpe.py input.mp4 --check

Uses only the Python standard library. The input file is not modified. The
video/audio frame data and the playback duration do not change; only the
chunks that hold the changed frames are moved to the end of the file and
rewritten (7 bytes of PCE are prepended to each changed frame).
"""
import argparse
import struct
import sys

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def boxes(b, start, end):
    while start + 8 <= end:
        size, kind = struct.unpack_from(">I4s", b, start)
        head = 8
        if size == 1:
            size = struct.unpack_from(">Q", b, start + 8)[0]
            head = 16
        elif size == 0:
            size = end - start
        if size < head or start + size > end:
            raise ValueError(f"Corrupt MP4 box: {kind!r} @ {start}")
        yield kind, start + head, start + size
        start += size


def flatten(b, start, end):
    out = {}
    for kind, s, e in boxes(b, start, end):
        if kind in CONTAINERS:
            out.update(flatten(b, s, e))
        else:
            out.setdefault(kind, (s, e))
    return out


def find_audio(b):
    moov = next(((s, e) for k, s, e in boxes(b, 0, len(b)) if k == b"moov"), None)
    if moov is None:
        raise ValueError("No moov box found (not an MP4/MOV file)")
    for kind, s, e in boxes(b, *moov):
        if kind == b"trak":
            t = flatten(b, s, e)
            if b"hdlr" in t and b[t[b"hdlr"][0] + 8:t[b"hdlr"][0] + 12] == b"soun":
                return t
    raise ValueError("No audio track found")


def sample_rate_index(b, t):
    """Verify AAC-LC stereo and return the sample rate index from the ASC."""
    s, e = t[b"stsd"]
    if b[s + 12:s + 16] != b"mp4a":
        raise ValueError("Audio is not AAC")
    p = b.find(b"esds", s, e)
    if p < 0:
        raise ValueError("Could not find esds (AAC configuration)")
    p += 8

    def descriptor(p):
        tag, p, size = b[p], p + 1, 0
        while True:
            byte = b[p]
            p += 1
            size = size << 7 | byte & 0x7F
            if not byte & 0x80:
                return tag, p, size

    tag, p, _ = descriptor(p)
    if tag != 3:
        raise ValueError("Could not parse the esds structure")
    flags = b[p + 2]
    p += 3 + (2 if flags & 0x80 else 0)
    if flags & 0x40:
        p += 1 + b[p]
    if flags & 0x20:
        p += 2
    tag, p, _ = descriptor(p)
    if tag != 4:
        raise ValueError("Could not parse the esds structure")
    tag, p, _ = descriptor(p + 13)
    if tag != 5:
        raise ValueError("AudioSpecificConfig is missing")
    cfg = b[p] << 8 | b[p + 1]
    aot, rate, channels = cfg >> 11, cfg >> 7 & 15, cfg >> 3 & 15
    if aot != 2 or channels != 2 or rate > 12:
        raise ValueError("Only AAC-LC stereo is supported (convert first with ffmpeg -c:a aac -ac 2)")
    return rate


def sample_table(b, t):
    """(file position, size, chunk number) of every audio frame."""
    s = t[b"stsz"][0]
    fixed, count = struct.unpack_from(">II", b, s + 4)
    if count == 0:
        raise ValueError("The frame table is empty")
    if fixed:
        raise ValueError("Files with a fixed frame size are not supported")
    sizes = struct.unpack_from(f">{count}I", b, s + 12)

    wide = b"co64" in t
    s = t[b"co64" if wide else b"stco"][0]
    n = struct.unpack_from(">I", b, s + 4)[0]
    chunks = struct.unpack_from(f">{n}{'Q' if wide else 'I'}", b, s + 8)

    s = t[b"stsc"][0]
    n = struct.unpack_from(">I", b, s + 4)[0]
    runs = [struct.unpack_from(">III", b, s + 8 + 12 * i) for i in range(n)]

    table, i, r = [], 0, 0
    for c, pos in enumerate(chunks, 1):
        while r + 1 < len(runs) and runs[r + 1][0] <= c:
            r += 1
        for _ in range(runs[r][1]):
            if i == count:
                break
            table.append((pos, sizes[i], c - 1))
            pos += sizes[i]
            i += 1
    if i != count or any(p + z > len(b) for p, z, _ in table):
        raise ValueError("The frame position table does not match the file")
    return table


def side_pce(rate):
    """PCE header bytes declaring '0 front + 1 side CPE (tag 0)' (no ICS)."""
    s = ("101"          # id_syn_ele = PCE
         "0000"         # element_instance_tag
         "01"           # object_type = AAC LC
         f"{rate:04b}"  # sampling_frequency_index (matches the stream)
         "0000"         # num_front = 0
         "0001"         # num_side  = 1
         "0000"         # num_back  = 0
         "00"           # num_lfe   = 0
         "000"          # num_assoc = 0
         "0000"         # num_cc    = 0
         "000"          # mono/stereo/matrix mixdown = none
         "1" "0000")    # side element 0: element_is_cpe=1, element_tag=0
    s += "0" * (-len(s) % 8) + "00000000"   # byte alignment + comment_len=0
    return int(s, 2).to_bytes(len(s) // 8, "big")


def first_element_is_cpe_tag0(frame):
    """Check that a final frame starts with 'CPE (tag 0)' (required to prepend the PCE)."""
    head = int.from_bytes(frame[:2], "big")
    bits = f"{head:016b}"
    return bits[:3] == "001" and bits[3:7] == "0000"


def main():
    ap = argparse.ArgumentParser(description="Change the layout by redeclaring the final frames as a side CPE")
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("-n", "--frames", type=int, default=4, help="number of frames to change (default: 4)")
    ap.add_argument("--check", action="store_true", help="only show how many frames have the PCE header")
    a = ap.parse_args()

    with open(a.input, "rb") as f:
        b = bytearray(f.read())
    t = find_audio(b)
    rate = sample_rate_index(b, t)
    pce = side_pce(rate)
    table = sample_table(b, t)

    if a.check:
        hit = [i for i, (p, z, _) in enumerate(table) if b[p:p + len(pce)] == pce]
        print(f"Frames with side-CPE header: {len(hit)} {hit} / total {len(table)}")
        return

    if not a.output:
        ap.error("an output file name is required")
    if not 1 <= a.frames < len(table):
        ap.error(f"the number of frames must be between 1 and {len(table) - 1}")
    first = len(table) - a.frames
    for pos, size, _ in table[first:]:
        if not first_element_is_cpe_tag0(b[pos:pos + size]):
            ap.error("the final frames are not in 'CPE (tag 0)' format — this method cannot be applied "
                     "(not ordinary stereo AAC, or the file has already been processed)")

    # Move the chunks holding the changed frames to a new mdat at the end of the
    # file, and update the size and position tables.
    stsz = t[b"stsz"][0]
    wide = b"co64" in t
    stco = t[b"co64" if wide else b"stco"][0]
    fmt, width = (">Q", 8) if wide else (">I", 4)
    cut = table[first][2]                       # first chunk to relocate

    data, offsets, base = bytearray(), {}, len(b) + 8
    for i, (pos, size, chunk) in enumerate(table):
        if chunk < cut:
            continue
        offsets.setdefault(chunk, base + len(data))
        if i < first:
            data += b[pos:pos + size]
        else:
            frame = pce + b[pos:pos + size]
            struct.pack_into(">I", b, stsz + 12 + 4 * i, len(frame))
            data += frame
    if not wide and base + len(data) >= 1 << 32:
        raise ValueError("Files over 4GB are not supported (co64 required)")
    for chunk, pos in offsets.items():
        struct.pack_into(fmt, b, stco + 8 + width * chunk, pos)
    b += struct.pack(">I4s", len(data) + 8, b"mdat") + data

    with open(a.output, "wb") as f:
        f.write(b)
    print(f"Done: redeclared the last {a.frames} frame(s) as side CPE → {a.output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, struct.error, IndexError) as err:
        sys.exit(f"Error: {err}")
