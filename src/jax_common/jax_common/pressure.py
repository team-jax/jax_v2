"""Pressure pads: Marveldex RA12P FSR + 10 kOhm divider + 10-bit ADC (model README 6.3),
and the PROVISIONAL CAN byte convention of frame 0x006 (docs/TODO.md #1):
6 bytes, byte i = round(adc10_i / 1023 * 255), pads in model README 6.1 order.
When TODO #1 is decided, only adc10_to_byte / byte_to_adc10 change.
"""
import math
from typing import Sequence

RA12P_GF = (5, 55, 100, 165, 260, 350, 470, 590, 750, 975, 1290, 1585, 1920, 2465, 3240, 4000)
RA12P_KOHM = (60, 19.5, 11.5, 8.8, 7.5, 6.8, 5.4, 4.4, 4.0, 3.5, 3.1, 2.9, 2.7, 2.6, 2.55, 2.5)
N_PADS = 6


def force_to_adc10(force_n: float, rc_kohm: float = 10.0) -> int:
    gf = force_n * 1000.0 / 9.80665
    if gf < RA12P_GF[0]:
        return 0
    gf = min(gf, RA12P_GF[-1])
    for i in range(len(RA12P_GF) - 1):
        g0, g1 = RA12P_GF[i], RA12P_GF[i + 1]
        if g0 <= gf <= g1:
            t = (math.log(gf) - math.log(g0)) / (math.log(g1) - math.log(g0))
            r = math.exp(math.log(RA12P_KOHM[i]) + t * (math.log(RA12P_KOHM[i + 1]) - math.log(RA12P_KOHM[i])))
            break
    return round(rc_kohm / (r + rc_kohm) * 1023)


def adc10_to_force_n(adc10: int, rc_kohm: float = 10.0) -> float:
    """Inverse of force_to_adc10 (datasheet curve; provisional until a weight calibration, TODO #2).
    0 -> 0 N. Readings below the 5 gf point give 5 gf; above the 4000 gf point give 4000 gf."""
    if adc10 <= 0:
        return 0.0
    out = min(adc10, 1023) / 1023.0
    r = rc_kohm * (1.0 - out) / out
    if r >= RA12P_KOHM[0]:
        gf = RA12P_GF[0]
    elif r <= RA12P_KOHM[-1]:
        gf = RA12P_GF[-1]
    else:
        for i in range(len(RA12P_KOHM) - 1):
            r0, r1 = RA12P_KOHM[i], RA12P_KOHM[i + 1]
            if r1 <= r <= r0:
                t = (math.log(r) - math.log(r0)) / (math.log(r1) - math.log(r0))
                gf = math.exp(math.log(RA12P_GF[i]) + t * (math.log(RA12P_GF[i + 1]) - math.log(RA12P_GF[i])))
                break
    return gf * 9.80665 / 1000.0


def adc10_to_byte(adc10: int) -> int:
    return round(adc10 / 1023 * 255)


def byte_to_adc10(b: int) -> int:
    return round(b / 255 * 1023)


def encode_pressure(forces_n: Sequence[float]) -> bytes:
    if len(forces_n) != N_PADS:
        raise ValueError(f"need {N_PADS} pad forces, got {len(forces_n)}")
    return bytes(adc10_to_byte(force_to_adc10(f)) for f in forces_n)


def decode_pressure(data: bytes) -> list:
    if len(data) != N_PADS:
        raise ValueError(f"pressure frame must be {N_PADS} bytes, got {len(data)}")
    return [byte_to_adc10(b) for b in data]
