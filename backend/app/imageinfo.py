"""Read image dimensions from the file header, without decoding any pixels.

A tiny file can expand to gigabytes when decoded (a "decompression bomb"), so
the API checks the declared size first. Only JPEG, PNG and WebP are recognised,
by content: the file name and MIME type are chosen by the sender.

A JPEG can also be slow rather than large: every progressive "scan" makes the
decoder visit the whole picture again, and an empty scan takes only 42 bytes.
"""
from __future__ import annotations

import re

MAX_JPEG_SCANS = 50        # ordinary progressive photos have about 10
MAX_JPEG_SEGMENTS = 2000   # ordinary photos have fewer than 200

# Start-of-frame markers carry the size. C4, C8 and CC are other segment types.
_JPEG_SOF = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
# Any marker followed by a length. Stray bytes, fill bytes (FF FF), stuffed zeros
# (FF 00) and restart markers (FF D0-D7) are skipped inside the regex engine. The
# pattern has no repetition, so the search time grows only linearly with file size.
_JPEG_MARKER = re.compile(rb"\xff[\xc0-\xcf\xd8-\xfe]")


class TooComplexError(ValueError):
    """The file is built in a way that would take unreasonably long to decode."""


def _jpeg(data: bytes) -> tuple[int, int] | None:
    size, scans, i = None, 0, 2
    for _ in range(MAX_JPEG_SEGMENTS):
        found = _JPEG_MARKER.search(data, i)
        if found is None:
            return size
        marker, i = data[found.end() - 1], found.end()
        if marker in (0xD8, 0xD9):          # a second start, or the end of the image
            return size
        # The decoder reads on after an impossible length (0 or 1), so this must too:
        # stopping here would let scans hide behind such a segment.
        length = max(2, int.from_bytes(data[i:i + 2], "big"))
        if marker in _JPEG_SOF and size is None:
            if i + 7 > len(data):
                return None
            size = int.from_bytes(data[i + 5:i + 7], "big"), int.from_bytes(data[i + 3:i + 5], "big")
        elif marker == 0xDA:
            if size is None:                # picture data before any size: invalid
                return None
            scans += 1
            if scans > MAX_JPEG_SCANS:
                raise TooComplexError("too many scans")
        i += length
    raise TooComplexError("too many segments")


def _png(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or data[12:16] != b"IHDR":
        return None
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def _webp(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30:
        return None
    kind = data[12:16]
    if kind == b"VP8X":
        return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
    if kind == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
        return (int.from_bytes(data[26:28], "little") & 0x3FFF,
                int.from_bytes(data[28:30], "little") & 0x3FFF)
    if kind == b"VP8L" and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def image_size(data: bytes) -> tuple[int, int] | None:
    """Return (width, height), or None if this is not a readable JPEG, PNG or WebP.

    Raises TooComplexError for a JPEG that would take unreasonably long to decode.
    """
    size = None
    if data.startswith(b"\xff\xd8"):
        size = _jpeg(data)
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        size = _png(data)
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        size = _webp(data)
    return size if size and size[0] > 0 and size[1] > 0 else None
