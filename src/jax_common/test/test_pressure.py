import pytest

from jax_common.pressure import (adc10_to_byte, adc10_to_force_n, byte_to_adc10, decode_pressure, encode_pressure,
                                 force_to_adc10, reorder_pads)


def test_force_to_adc10_datasheet_points():
    assert force_to_adc10(0.0) == 0
    assert force_to_adc10(0.04) == 0      # < 5 gf
    assert force_to_adc10(1.0) == 478
    assert force_to_adc10(2.0) == 563
    assert force_to_adc10(50.0) == 818    # clipped at 4000 gf


def test_byte_convention_roundtrip():
    assert adc10_to_byte(478) == 119 and adc10_to_byte(563) == 140 and adc10_to_byte(818) == 204
    # byte 0 covers adc10 0..3 and decodes to 0 (no load); every other byte to the middle of its bin
    assert all(abs(byte_to_adc10(adc10_to_byte(a)) - a) <= (3 if adc10_to_byte(a) == 0 else 2) for a in range(1024))
    assert decode_pressure(encode_pressure([0, 1.0, 2.0, 50.0, 0, 0])) == [
        0, byte_to_adc10(119), byte_to_adc10(140), byte_to_adc10(204), 0, 0]


def test_encode_rejects_wrong_count():
    with pytest.raises(ValueError):
        encode_pressure([0, 0, 0, 0, 0])


def test_adc10_to_force_inverse():
    assert adc10_to_force_n(0) == 0.0
    for f in (0.2, 1.0, 2.0, 10.0):
        assert abs(adc10_to_force_n(force_to_adc10(f)) - f) / f < 0.05
    assert abs(adc10_to_force_n(1023) - 4000 * 9.80665 / 1000) < 1e-6


def test_firmware_byte_formula():
    """team-jax/CAN_STM feature/fsr-pressure-sensors (54bacfd) Fsr_Send: byte = 12-bit ADC >> 4.
    Decoding takes the middle of the 16-count bin; byte 0 stays 0 (no load)."""
    for a in range(1024):
        assert adc10_to_byte(a) == round(a / 1023 * 4095) >> 4
    assert byte_to_adc10(0) == 0
    assert byte_to_adc10(119) == 478 and byte_to_adc10(255) == 1021
    assert all(abs(byte_to_adc10(adc10_to_byte(a)) - a) <= (3 if adc10_to_byte(a) == 0 else 2) for a in range(1024))


def test_reorder_pads():
    """Firmware sensor k+1 -> model pad order (README 6.1); wiring not decided yet: identity by default."""
    v = [10, 11, 12, 13, 14, 15]
    assert reorder_pads(v) == v
    assert reorder_pads(v, [3, 4, 5, 0, 1, 2]) == [13, 14, 15, 10, 11, 12]
    for bad in ([0, 1, 2, 3, 4], [0, 0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 6]):
        with pytest.raises(ValueError):
            reorder_pads(v, bad)
