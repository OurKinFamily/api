"""Taking the GPS out of a JPEG must take out the GPS and nothing else.

Built from a real Pillow-written JPEG carrying a GPS block, a camera model
and a picture, so the checks are on what an EXIF reader would actually see.
"""
import io
import struct

from PIL import Image

from app.services.strip_gps import XMP_HEADER, strip_jpeg_gps

GPS = {1: "N", 2: (42.0, 48.0, 58.79), 3: "W", 4: (71.0, 3.0, 50.47), 6: 54.0}


def _jpeg(gps=True, model="iPhone 11") -> bytes:
    img = Image.new("RGB", (16, 16), (200, 120, 40))
    exif = Image.Exif()
    exif[0x0110] = model
    if gps:
        exif.get_ifd(0x8825).update(GPS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif, quality=90)
    return buf.getvalue()


def _scan(data: bytes) -> bytes:
    """The compressed picture: everything from start-of-scan on."""
    return data[data.index(b"\xff\xda"):]


def test_the_gps_is_gone_and_the_camera_stays():
    before = _jpeg()
    assert Image.open(io.BytesIO(before)).getexif().get_ifd(0x8825)      # really had GPS
    after = strip_jpeg_gps(before)
    exif = Image.open(io.BytesIO(after)).getexif()
    assert not exif.get_ifd(0x8825)
    assert exif[0x0110] == "iPhone 11"


def test_it_is_lossless():
    before = _jpeg()
    after = strip_jpeg_gps(before)
    assert len(after) == len(before)
    assert _scan(after) == _scan(before)
    # No trace of the coordinates' bytes left either (rationals: 42/1).
    assert struct.pack("<II", 42, 1) not in after and struct.pack(">II", 42, 1) not in after


def test_a_photo_without_gps_is_unchanged():
    data = _jpeg(gps=False)
    assert strip_jpeg_gps(data) == data


def test_not_a_jpeg_is_left_alone():
    assert strip_jpeg_gps(b"\x89PNG....") == b"\x89PNG...."


def _with_segment(data: bytes, payload: bytes) -> bytes:
    seg = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    return data[:2] + seg + data[2:]


def test_xmp_that_carries_a_location_is_dropped():
    xmp = XMP_HEADER + b"<x:xmpmeta><exif:GPSLatitude>42,48.98N</exif:GPSLatitude></x:xmpmeta>"
    out = strip_jpeg_gps(_with_segment(_jpeg(gps=False), xmp))
    assert b"GPSLatitude" not in out and _scan(out) == _scan(_jpeg(gps=False))


def test_exif_that_does_not_hold_together_is_dropped_whole():
    broken = b"Exif\x00\x00" + b"II*\x00" + struct.pack("<I", 9999) + b"\x00" * 8
    out = strip_jpeg_gps(_with_segment(_jpeg(gps=False), broken))
    assert b"Exif\x00\x00II*\x00\x0f'" not in out
    assert out.count(b"Exif\x00\x00") == 1          # only the photo's own, intact one
