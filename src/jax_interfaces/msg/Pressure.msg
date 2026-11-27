# Pressure pads, model README 6.1 order (finger 1, 2, thumb first links; then distal links). finger_node.
std_msgs/Header header
float32[6] adc01       # 10-bit ADC / 1023 (policy input, model README 6.3)
float32[6] force_n     # N, RA12P datasheet inverse (provisional, docs/TODO.md #2)
