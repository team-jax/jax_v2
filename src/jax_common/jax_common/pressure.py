"""Pressure pads: Marveldex RA12P FSR + 10 kOhm divider + 10-bit ADC (model README 6.3), and the CAN frame
0x006 of the STM32 firmware (team-jax/CAN_STM, branch feature/fsr-pressure-sensors, 54bacfd, Fsr_Send):
6 bytes every 100 ms, byte k = 12-bit ADC of sensor k+1 >> 4 (divider 3V - FSR - pin - 10 kOhm - GND).
The model works in 10-bit counts (adc10); adc10_to_byte / byte_to_adc10 convert. Which firmware sensor sits on
which pad is not decided yet (docs/TODO.md #1): reorder_pads maps them, identity by default.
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
    """Model 10-bit count -> firmware byte (12-bit ADC >> 4)."""
    return round(adc10 / 1023 * 4095) >> 4


def byte_to_adc10(b: int) -> int:
    """Firmware byte -> model 10-bit count, at the middle of the 16-count bin (0 stays 0: no load)."""
    if b <= 0:
        return 0
    return round(((b << 4) + 8) / 4095 * 1023)


def reorder_pads(values, order=None) -> list:
    """Firmware sensor order -> model pad order (README 6.1): pad k = values[order[k]]. None = identity."""
    values = list(values)
    if order is None:
        return values
    order = list(order)
    if len(order) != N_PADS or sorted(order) != list(range(N_PADS)):
        raise ValueError(f"pad order must be a permutation of 0..{N_PADS - 1}, got {order}")
    return [values[i] for i in order]


def encode_pressure(forces_n: Sequence[float]) -> bytes:
    if len(forces_n) != N_PADS:
        raise ValueError(f"need {N_PADS} pad forces, got {len(forces_n)}")
    return bytes(adc10_to_byte(force_to_adc10(f)) for f in forces_n)


def decode_pressure(data: bytes) -> list:
    if len(data) != N_PADS:
        raise ValueError(f"pressure frame must be {N_PADS} bytes, got {len(data)}")
    return [byte_to_adc10(b) for b in data]
