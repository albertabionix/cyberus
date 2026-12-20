"""Battery voltage and every servo's count. Reads only, nothing moves.
  python3 scan.py        python3 scan.py off   (torque off on all 12)"""
import sys

import config as C
from bus import Bus

bus = Bus(C.PORT, C.BAUD)
if sys.argv[1:] == ["off"]:
    bus.unload(C.IDS)
    sys.exit("torque off")
b = bus.battery_mv()
print("battery:", "no reply" if b is None else f"{b / 1000:.2f} V")
r = {}
for _ in range(3):
    r.update(bus.read([i for i in C.IDS if i not in r]))
for leg, ids in C.LEGS.items():
    cells = [f"{n} {i}: {str(r.get(i, '---')):>5}{'!' if i in r and not 0 <= r[i] <= 1000 else ' '}"
             for n, i in zip(("abad", "arm1", "arm2"), ids)]
    print(leg, "  ".join(cells))
miss = [i for i in C.IDS if i not in r]
out = [i for i in r if not 0 <= r[i] <= 1000]
print("all 12 answered" if not miss else f"no reply from {miss}")
if out:
    print(f"! outside 0..1000 (a move command would swing them back in): {sorted(out)}")
