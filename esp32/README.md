# ESP32 signal heads

Four three-lamp signal heads (north, east, south, west) on an ESP32-WROOM-32, driven by
the Raspberry Pi over USB serial. The Pi makes every timing decision; the ESP32 lights the
LEDs, refuses unsafe states on its own, and falls back to flashing amber if the Pi stops
talking.

## Wiring

Active high: `GPIO → 220 Ω → LED anode (long leg)`, cathode → GND.

| Head | Red | Amber | Green |
| --- | --- | --- | --- |
| North | 13 | 14 | 27 |
| East | 21 | 22 | 23 |
| South | 17 | 18 | 19 |
| West | 26 | 25 | 16 |

The junction serves **one approach at a time**: north → east → south → west. Each green is
followed by amber, and as the amber ends the next approach turns green, with no all-red in
between. **North is the camera road**: its green time comes from the vehicle count. East,
south and west get fixed green times. At most one head is ever green or amber; the other
three are red.

At each handover the board switches the old head to red a fraction of a millisecond before
switching the new one to green. That ordering is what guarantees two directions are never lit
together, and it is far too short to see.

GPIO 14 outputs a short signal while the ESP32 boots, so the north amber may flicker for
an instant at power-up. That is harmless.

## Flash the firmware

1. Arduino IDE → Boards Manager → install **esp32 by Espressif Systems**.
2. Open `esp32/traffic_signal/traffic_signal.ino`, choose board **ESP32 Dev Module** and
   the right port, then Upload. No extra libraries are needed.
3. Serial Monitor at **115200**, line ending **Newline**. You should see
   `READY esp32-signal v2 one-at-a-time heads=N,E,S,W`, and all heads flashing amber.

You can drive it by hand from the serial monitor: `TEST` walks every lamp, and
`SET N=G E=R S=R W=R` turns north green. After 2 s without another command it goes
back to flashing amber. The banner says `v2 one-at-a-time`; if yours says `v1`, re-upload.

## Protocol

One ASCII line per command, case-insensitive, one reply each.

| Command | Reply | Meaning |
| --- | --- | --- |
| `SET N=G E=R S=R W=R` | `OK` / `ERR …` | All four heads at once (`R`, `A`/`Y`, `G`). At most one non-red. Also a heartbeat |
| `HB` | `OK` | Heartbeat without changing anything |
| `FLASH` | `OK` | Flashing amber now (the Pi sends this when it stops) |
| `STATUS` | `STATUS mode=… commanded …` | Current mode and aspects |
| `PING` | `PONG` | Link check |
| `TEST` | `OK test done` | Lamp walk; only while not under control |

The board also prints `READY` on boot, and `FAILSAFE`, `RECOVERING` and `NORMAL` when its
mode changes.

## Safety behaviour

- **Conflicting greens are refused on the board itself.** A `SET` with more than one head
  green or amber gets `ERR conflict`, and the old state stays. The Pi checks the same thing
  before sending, so this is a second, independent layer.
- **No two lamps lit at once, even during a change.** Every changing head is switched off
  first, and only then are the new amber/green lamps switched on.
- **Heartbeat failsafe.** No valid `SET`/`HB` for 2 s (Pi crashed, cable pulled, program
  stopped) → flashing amber on every head. It never stays on green.
- **Safe recovery.** When commands resume, every head holds red for 3 s before following
  the Pi again, so green never appears straight out of a fault. Booting counts as a fault.

## Run it from the Pi

```bash
sudo apt install -y python3-serial         # setup.sh already does this
python3 stage1/esp32_test.py               # link check + lamp walk + failsafe demo
python3 stage1/run.py --random --output console,esp32
python3 stage1/run.py --detector --output console,esp32,web
```

Options: `--esp32-port /dev/ttyUSB0` (auto-detected otherwise); `--cross-green 8` sets the
fixed green for east, south and west, or give each its own with `--east-green`,
`--south-green`, `--west-green`. If the port gives "permission denied":
`sudo usermod -aG dialout $USER`, then log out and back in.

If the cable is pulled mid-run the controller keeps running, the board flashes amber, and
the Pi reconnects on its own once the cable is back.
