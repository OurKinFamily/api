"""Take the GPS out of a JPEG without touching the picture.

For someone without CAN_VIEW_EXACT_LOCATIONS. The detail panel already shows
them only the town, but the original file — what the lightbox and the
download serve — carries the exact spot in its EXIF, readable by any photo
viewer's "info" pane.

Lossless by construction: the EXIF GPS block is blanked in place (its entries
and the values they point to overwritten with zeros, its entry count set to 0),
so nothing moves, no offset needs rewriting, and the compressed image data is
the same bytes. An XMP packet that mentions GPS is dropped whole — XMP is a
separate segment, so removing it shifts nothing either.

Fails closed: if the EXIF can't be walked safely, the whole EXIF segment is
dropped instead. Losing the camera model for one odd file beats leaking a
house.
"""
import struct

GPS_IFD_TAG = 0x8825
# Bytes per value for each TIFF field type (1 BYTE … 12 DOUBLE).
TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
EXIF_HEADER = b"Exif\x00\x00"
XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"


class _Unsafe(Exception):
    """The EXIF doesn't hold together; drop it rather than guess."""


def _blank_gps(tiff: bytearray) -> None:
    """Blank the GPS IFD inside a TIFF block, in place. Raises _Unsafe."""
    if len(tiff) < 8 or tiff[:2] not in (b"II", b"MM"):
        raise _Unsafe
    e = "<" if tiff[:2] == b"II" else ">"

    def u16(o):
        if o + 2 > len(tiff):
            raise _Unsafe
        return struct.unpack_from(e + "H", tiff, o)[0]

    def u32(o):
        if o + 4 > len(tiff):
            raise _Unsafe
        return struct.unpack_from(e + "I", tiff, o)[0]

    ifd0 = u32(4)
    gps = None
    for i in range(u16(ifd0)):
        entry = ifd0 + 2 + 12 * i
        if u16(entry) == GPS_IFD_TAG:
            gps = u32(entry + 8)
    if gps is None:
        return

    n = u16(gps)
    if gps + 2 + 12 * n + 4 > len(tiff):
        raise _Unsafe
    for i in range(n):
        entry = gps + 2 + 12 * i
        size = TYPE_SIZE.get(u16(entry + 2), 0) * u32(entry + 4)
        if size > 4:                       # value lives elsewhere; blank it there
            off = u32(entry + 8)
            if off + size > len(tiff):
                raise _Unsafe
            tiff[off:off + size] = bytes(size)
    tiff[gps + 2:gps + 2 + 12 * n] = bytes(12 * n)
    struct.pack_into(e + "H", tiff, gps, 0)


def strip_jpeg_gps(data: bytes) -> bytes:
    """DATA with its GPS removed. Not a JPEG → returned unchanged."""
    if data[:2] != b"\xff\xd8":
        return data
    out = bytearray(data[:2])
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break                                   # lost sync; keep the rest as-is
        marker = data[i + 1]
        if marker == 0xDA:                          # start of scan: the picture itself
            break
        length = struct.unpack_from(">H", data, i + 2)[0]
        seg = data[i:i + 2 + length]
        payload = seg[4:]
        if marker == 0xE1 and payload.startswith(EXIF_HEADER):
            tiff = bytearray(payload[len(EXIF_HEADER):])
            try:
                _blank_gps(tiff)
                out += seg[:4] + EXIF_HEADER + tiff
            except _Unsafe:
                pass                                # drop the whole EXIF segment
        elif marker == 0xE1 and payload.startswith(XMP_HEADER) and b"GPS" in payload:
            pass                                    # drop XMP that carries a location
        else:
            out += seg
        i += 2 + length
    out += data[i:]
    return bytes(out)
