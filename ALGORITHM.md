# Adaptive Green Time Algorithm

The decision procedure that converts detected vehicles into a green light duration.
Companion to [ARCHITECTURE.md](ARCHITECTURE.md), which covers the system as a whole.

**In one sentence:** once per cycle, at the instant the approach is about to receive green,
the smoothed vehicle demand is converted into the time physically required to discharge that
queue, clamped between a minimum and maximum, and then held for the whole interval.

**Junction layout:** four approaches served one at a time, north → east → south → west.
**North** is the camera-monitored approach — it is "approach A" throughout this document, and
the only one whose green is computed. East, south and west get fixed greens ($G_B$ each, or
individually set).

---

## 1. Notation and variables

### 1.1 Inputs

| Symbol | Code identifier | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- | --- |
| $t$ | `now` | float | s | monotonic clock | Current time, injected as a parameter (never read inside the state machine) |
| $k_c$ | `counts[c]` | int | vehicles | perception layer | Instantaneous count of class $c$ in the newest detection result |
| $\mathcal{C}$ | `classes` | set | — | `classes.txt` | Vehicle classes in use, e.g. {car, truck, bus} |

### 1.2 Parameters (constants, set in `traffic_signal/config.py`)

| Symbol | Code identifier | Value | Unit | Meaning |
| --- | --- | --- | --- | --- |
| $w_c$ | `weights[c]` | see §1.5 | PCU / vehicle | Passenger Car Unit weight of class $c$ |
| $L$ | `startup_lost` | 2.0 | s | Startup lost time — the front vehicle reacting and moving off |
| $s$ | `saturation_flow` | 1800 | PCU / h | Saturation flow per lane; standard practice is 1800–2000 |
| $C$ | `lane_capacity` | 8.0 | PCU | What the lane holds bumper to bumper |

| $A$ | `amber` | 3.0 | s | Amber interval (safety, not scaled) |
| $R$ | `all_red` | 0.0 | s | Optional all-red pause after each amber. 0 = none: the next approach turns green as the amber ends |
| $G_B$ | `cross_green` | 8.0 | s | Fixed green for each of east, south, west (`east_green`, `south_green`, `west_green` override) |
| $W$ | `smoothing_seconds` | 3.0 | s | Rolling median window |
| $\tau_L$ | `band_low` | 0.25 | — | Upper bound of the LOW band |
| $\tau_H$ | `band_high` | 0.60 | — | Lower bound of the HIGH band |
| $\epsilon$ | `empty_threshold` | 0.5 | PCU | Below this the approach counts as empty |
| $f$ | `tick_hz` | 10 | Hz | Control loop rate |
| — | `skip_when_empty` | true | bool | Whether a zero-demand phase is skipped |
| — | `mode` | `adaptive` | enum | `adaptive` or `fixed` (baseline) |

### 1.3 Derived quantities

Note that $h$ and $G_{\max}$ are **derived, not chosen**. That is the point: it leaves no
constant in the system that was tuned by eye.

| Symbol | Code identifier | Definition | Unit | Value at defaults |
| --- | --- | --- | --- | --- |
| $h$ | `headway` | $3600 / s$ | s / PCU | 2.0 |
| $A_u$ | `amber_usable` | $A - 1$ — amber time vehicles still discharge in | s | 2.0 |
| $G_{\min}$ | `min_green` | $L + h$ — shortest green serving one vehicle | s | 4.0 |
| $G_{\max}$ | `max_green` | $L + C h - A_u$ — displayed green to clear a full lane | s | 16.0 |
| $n_c$ | `smoothed[c]` | Median of $k_c$ over window $W$ | vehicles | — |
| $S$ | `score` | $\sum_{c \in \mathcal{C}} w_c \, n_c$ | PCU | — |
| $\rho$ | `capacity_fraction` | $\min(1, S / C)$ | — | — |
| `band` | `band` | LOW if $\rho < \tau_L$, HIGH if $\rho > \tau_H$, else MEDIUM | — | — |
| $G_A$ | `green_a` | $\mathrm{clamp}(L + S h - A_u,\; G_{\min},\; G_{\max})$ | s | 4.0–16.0 |
| $T$ | `cycle_length` | $G_A + 3G_B + 4(A + R) \;=\; G_A + 36$ | s | 40–52 (33 with north skipped) |

Because the same amber credit appears in $G_{\max}$, green saturates at $S = C$ exactly — the
moment the lane is full, no earlier and no later. Verified across $C \in \{3, 4, 6, 8, 12\}$.

$G_{\min}$ is deliberately **not** amber-credited: it is a perception and safety floor on
*displayed* green, not a discharge calculation. Credited, it would come out at 2 s, which is
too short to be safe.

All four derived values may be overridden. Setting $G_{\max}$ below $L + Ch - A_u$ means a full
lane cannot clear in one cycle, which is oversaturation (§4.6).

### 1.4 State variables

| Symbol | Code identifier | Type | Meaning |
| --- | --- | --- | --- |
| $P$ | `interval` | enum | Current interval: `N_GREEN`, `N_AMBER`, then the same two for `E_`, `S_`, `W_` (plus `X_ALL_RED` only if $R > 0$) |
| $t_{end}$ | `interval_end` | float, s | Absolute time the current interval expires |
| $G^{*}$ | `granted_green` | float, s | Green value decided at grant time and **frozen** for the interval |
| — | `remaining` | float, s | $t_{end} - t$, for the countdown display |
| — | `cycle_index` | int | Completed cycles, for logging |

### 1.5 PCU weights

Aligned with Indian Roads Congress practice so the numbers are citable rather than invented.

| Class | $w_c$ | Justification |
| --- | --- | --- |
| car | 1.0 | Reference unit by definition |
| bus | 3.0 | Standard IRC value |
| truck | 3.0 | IRC values range 3.0–4.5 by road type; use 1.5 if the vehicle is really a light commercial |
| motorcycle | 0.5 | Standard IRC value |
| bicycle | 0.5 | Standard IRC value |

This is what makes vehicle *type* functional rather than decorative: a bus occupies more road
space and takes longer to clear than a car, so it earns proportionally more green time.

### 1.6 Metrics recorded per cycle

| Code identifier | Unit | Definition |
| --- | --- | --- |
| `score_at_grant` | PCU | $S$ at the moment green was granted |
| `green_awarded` | s | $G^{*}$ |
| `vehicles_cleared` | vehicles | Drop in count between grant and end of green |
| `wasted_green_s` | s | Green seconds accumulated while $S < \epsilon$ |
| `delay_vehicle_seconds` | PCU·s | $\int S \, dt$ accumulated while the approach is red |

`wasted_green_s` and `delay_vehicle_seconds` are the two figures that quantify the benefit
over a fixed timer.

---

## 2. The algorithm

### 2.1 Control loop

Runs at $f$ = 10 Hz. Note that demand samples are pushed **only when a new detection result
arrives** (≈5 Hz), not on every tick — otherwise the same frame is counted repeatedly and
biases the median.

```
loop every 1/f seconds:
    snapshot ← source.poll()                  # new counts, or None if unchanged
    if snapshot is not None:
        estimator.add(snapshot.counts, now)   # ≈5 Hz, detection rate

    demand ← estimator.current()              # median-smoothed, every tick
    state  ← state_machine.tick(now, demand)
    output.apply(state)                       # asserts no conflicting greens
    trace.record(now, demand, state)
```

### 2.2 Demand estimation

```
add(counts, now):
    window.append((now, counts))
    drop entries older than (now − W)

current():
    if window spans < W seconds:
        return DemandSample(score = UNKNOWN)      # cold start, see §4.1
    for each class c in C:
        smoothed[c] ← median([counts[c] for each sample in window])
    score ← Σ weights[c] × smoothed[c]
    rho   ← min(1, score / C)
    band  ← LOW if rho < τ_L else HIGH if rho > τ_H else MEDIUM
    return DemandSample(smoothed, score, band, rho)
```

**Median rather than mean.** With one dropped detection out of ~15 samples a mean shifts
noticeably while a median does not move at all. Counts are integers, so an even-length window
can yield fractional medians (0 and 1 → 0.5), which is why the empty test uses $\epsilon$ =
0.5 PCU rather than exact zero.

### 2.3 State machine

```
tick(now, demand):
    if now < interval_end:
        return (interval, remaining = interval_end − now, granted_green)

    switch interval:                        # interval has expired, advance
        N_GREEN    → begin(N_AMBER,   A)
        N_AMBER    → begin(E_GREEN,   G_E)   # amber hands straight over to the next green
        E_GREEN    → begin(E_AMBER,   A)     # same pattern for E, S, W:
        ...                                  #   GREEN (fixed) → AMBER
        W_AMBER    → grant(demand)          ← the only adaptive decision

    (with the optional R > 0, an X_ALL_RED of R seconds follows every X_AMBER)

begin(next_interval, duration):
    interval     ← next_interval
    interval_end ← now + duration
```

### 2.4 The grant decision

This is the entire adaptive mechanism. Everything else is bookkeeping.

```
grant(demand):
    if mode == FIXED:                       # baseline for comparison
        begin(N_GREEN, fixed_green)
        granted_green ← fixed_green
        return

    S ← demand.score

    if S is UNKNOWN:                        # cold start or dead source
        begin(N_GREEN, G_min)               # never skip on missing data
        granted_green ← G_min
        return

    if S < ε and skip_when_empty:
        begin(E_GREEN, G_E)                 # skip north entirely
        return                              # no clearance needed: north never went green

    G_A ← L + S × h − A_u
    G_A ← clamp(G_A, G_min, G_max)
    begin(N_GREEN, G_A)
    granted_green ← G_A                     # frozen for the whole interval
    cycle_index  ← cycle_index + 1
```

---

## 3. The green time formula

$$G_A = \mathrm{clamp}\big(L + S h - A_u,\; G_{\min},\; G_{\max}\big)$$

$$h = \frac{3600}{s} \qquad A_u = A - 1 \qquad G_{\min} = L + h
\qquad G_{\max} = L + C h - A_u$$

Expanded at the defaults: $G_A = \mathrm{clamp}(2.0 + 2.0\,S - 2.0,\; 4.0,\; 16.0)$.

The $-A_u$ term is **effective-green accounting**: vehicles keep discharging through most of
the amber interval, so that time is productive and the displayed green can be shorter by the
same amount. Omitting it over-allocates green by ~2 s every cycle.

### 3.1 Why this form

Every constant has physical meaning, and none is tuned by eye. Only the first three are free:

| Constant | Meaning | Where it comes from |
| --- | --- | --- |
| $L$ | The front vehicle perceiving green and moving off | Standard startup lost time, ~2 s |
| $s$ | Saturation flow per lane | IRC / HCM practice, 1800–2000 PCU/h |
| $C$ | Lane capacity | **Measured** from your layout |
| $h = 3600/s$ | Time for each PCU to cross the stop line | Derived |
| $A_u = A - 1$ | Amber time vehicles still discharge in | Derived, 1 s clearance allowance |
| $G_{\min} = L + h$ | Shortest green that serves one vehicle | Derived |
| $G_{\max} = L + Ch - A_u$ | Displayed green to clear a full lane | Derived |

So the claim being made is: *displayed green equals the time physically required to discharge
the measured queue, less the amber time already doing that work, bounded by a safety floor and
by the time a full lane takes to clear.* That is the same reasoning real vehicle-actuated
controllers use.

Two things close the loop. Deriving $G_{\max}$ means green saturates at exactly $S = C$ — the
algorithm stops responding to demand precisely when the lane is full. And crediting the amber
means it does not pay twice for time the vehicles are already using, which shortens every cycle
by $A_u$ seconds at no cost in throughput.

### 3.2 Why not simple proportion

An earlier draft used

$$G_A = G_{\min} + (G_{\max} - G_{\min}) \cdot \min(1, S/C)$$

which produces a similar curve but where both $G_{\max}$ and the mapping are arbitrary. Three
concrete disadvantages:

1. No constant means anything physically, so nothing can be justified from first principles.
2. It *asserts* that $S = C$ maps to $G_{\max}$; the discharge form *derives* it.
3. It does not transfer — change the lane length and the constants must be retuned by hand.

**The discharge form in §3 is authoritative.** Section 8.3 of `ARCHITECTURE.md` references
this document.

### 3.3 Response curve

With $L = 2.0$, $s = 1800$ (so $h = 2.0$), $A_u = 2.0$, $C = 8$ (so $G_{\max} = 16.0$),
$G_{\min} = 4.0$, and the default fixed intervals:

| $S$ (PCU) | $L + Sh - A_u$ | $G_A$ after clamp | Cycle $T = G_A + 36$ | |
| --- | --- | --- | --- | --- |
| 0 | — | north skipped | 33 s | |
| 1 | 2.0 | **4.0** | 40 s | at minimum |
| 2 | 4.0 | 4.0 | 40 s | minimum exactly |
| 3 | 6.0 | 6.0 | 42 s | |
| 4 | 8.0 | 8.0 | 44 s | |
| 6 | 12.0 | 12.0 | 48 s | |
| 8 | 16.0 | **16.0** | 52 s | lane full, at maximum |
| 10 | 20.0 | 16.0 | 52 s | **oversaturated** |
| 13 | 26.0 | 16.0 | 52 s | **oversaturated** |

Green saturates at $S = C = 8$ PCU by construction. Below $S = (G_{\min} + A_u - L)/h = 2$ PCU
the minimum dominates. The useful adaptive range is therefore **2 to 8 PCU**.

### 3.4 Worked example

Four cars, one bus, two trucks:

```
n_car = 4,  n_bus = 1,  n_truck = 2

S = 4(1.0) + 1(3.0) + 2(3.0)
  = 4 + 3 + 6
  = 13 PCU

G_A = 2.0 + 13 × 2.0 − 2.0 = 26.0 s   →  clamp to 16.0 s

ρ    = min(1, 13/8) = 1.0             →  band = HIGH
T    = 16 + 36 = 52 s

OVERSATURATED: the queue needs 26 s of displayed green but only 16 s is
available, so roughly 5 PCU are left standing for the next cycle.
```

The same seven vehicles as all cars:

```
S    = 7 × 1.0 = 7 PCU
G_A  = 2.0 + 7 × 2.0 − 2.0 = 14.0 s   →  within bounds, granted as-is
ρ    = 7/8 = 0.875                    →  band = HIGH
T    = 14 + 36 = 50 s
```

Seven vehicles, but 16 s (and oversaturated) versus 14 s (and clearing) depending on what
they are. That difference is the entire justification for classifying vehicle type rather
than merely counting.

---

## 4. Edge cases

### 4.1 Cold start

For the first $W$ seconds the window is not full and the score is `UNKNOWN`. Grant
$G_{\min}$ — do **not** treat unknown as empty, or the approach is skipped on startup.

### 4.2 Demand source unavailable

If the source returns `None` for longer than a timeout (camera failure, detector crash),
treat the score as `UNKNOWN` and grant $G_{\min}$, logging a warning. **Never skip on missing
data**: a dead camera would otherwise mean the approach never receives green again.

### 4.3 Demand appearing during green

The granted value is frozen, so a vehicle arriving mid-green does not extend the interval; it
is served on the next cycle. This is intentional — a countdown that changes while running
looks broken, and one clean number per cycle is what makes the CSV log analysable.

### 4.4 Demand vanishing during green

Green is not cut short. The remaining seconds are logged as `wasted_green_s`, which is
precisely the quantity the adaptive controller is supposed to reduce relative to the fixed
baseline.

### 4.5 Fractional scores

Median smoothing of integer counts produces fractional values. Handled by using
$\epsilon = 0.5$ PCU for the empty test rather than exact equality with zero.

### 4.6 Oversaturation

When $L + Sh > G_{\max}$ the queue physically cannot clear in one green. This is *reported*,
not hidden: `GreenDecision.oversaturated` is set, the console says how much green was actually
needed, and `SignalStateMachine.oversaturated_cycles` counts the occurrences. "Demand exceeded
capacity in 3 of 14 cycles" is a measurement worth having, and oversaturation is the correct
technical term rather than something to paper over.

With $G_{\max}$ derived, this can only happen when the measured score exceeds lane capacity.
That is reachable in a miniature setup because PCU weights track *real* vehicle lengths: a toy
bus weighs 3 PCU but is not three toy-car-lengths long, so a physically full lane of toy buses
scores above $C$. Capping $G_{\max}$ deliberately below $L + Ch$ for a shorter demo cycle also
produces it, which is realistic — real signals routinely run max greens below what a saturated
queue would need.

### 4.7 Amber

Never shortened, never skipped, never adaptive, under any condition. Amber derives from
reaction time and stopping distance, not from demand.

---

## 5. Properties

| Property | Guaranteed by |
| --- | --- |
| **Bounded** | $G_A \in [G_{\min}, G_{\max}]$ by construction |
| **Self-calibrating** | $h$ follows from saturation flow and $G_{\max}$ from lane capacity, so green saturates exactly at $S = C$ with no constant tuned by eye |
| **Monotonic** | $\partial G_A / \partial S = h > 0$ within the clamp range: more demand never yields less green |
| **Starvation-free (B)** | $G_{\max}$ bounds A, and the fixed cycle order guarantees B is served every cycle |
| **Starvation-free (A)** | A is skipped only when $S < \epsilon$; any real demand grants at least $G_{\min}$ |
| **Safe** | An amber always separates one approach's green from the next; at most one approach is ever non-red, asserted at the output boundary |
| **Stable** | Median smoothing plus a frozen grant value prevents flicker |
| **Deterministic** | Same inputs and clock produce the same output, so it is unit-testable |

### 5.1 Complexity

Per tick: $O(|\mathcal{C}| \cdot |window|)$ for the medians, where $|\mathcal{C}| \le 6$ and
$|window| \approx W \times 5 = 15$ samples. Negligible against inference cost — the
controller is not a performance consideration.

---

## 6. Baseline for comparison

`--mode fixed` grants a constant `fixed_green` (default 20 s) and ignores demand entirely.
Running identical vehicle arrangements under both modes yields the comparison that converts
a demonstration into a measured result:

| Metric | Fixed | Adaptive | Meaning |
| --- | --- | --- | --- |
| `wasted_green_s` | high | low | Green given to an empty approach |
| `delay_vehicle_seconds` | high | low | PCU·seconds spent waiting at red |
| `vehicles_cleared` | equal | equal | Throughput should not regress |
| mean cycle length | constant 56 s | 33–52 s | Adaptivity, visible |

Without this table, "adaptive" is a claim. With it, it is a result.

---

## 7. Relationship to standard methods

| Method | Applicability here |
| --- | --- |
| **Vehicle-actuated control** | What this algorithm is. Real controllers use loop detectors; here a camera replaces the loop. |
| **Webster's method** | The classical reference for signal timing, deriving optimal cycle length from flow ratios across approaches. Requires flow *rates* (vehicles/hour) and at least two measured approaches, so not applicable to a single-camera prototype — but the right thing to cite when extending to four approaches. |
| **Green extension / gap-out** | The other half of real actuated control: extend while vehicles keep arriving, terminate when the approach clears. Omitted because stationary toys never depart, so extension would run to $G_{\max}$ every cycle unless cars are physically removed mid-phase. |
| **Reinforcement learning** | Out of scope. Requires a simulator such as SUMO to train against and is impractical to validate on physical hardware at this scale. |

**Honest framing:** this algorithm contains no learning. It is a deterministic rule applied
to a CNN-derived measurement. The AI in the project is the perception layer; the control is
classical vehicle-actuated logic. That is a defensible design, but a writeup should not imply
the timing policy is learned.

---

## 8. Tuning guide

Change $C$ first. It is the one parameter you should measure rather than tune, and it moves
$G_{\max}$ with it automatically.

| Symptom | Adjust |
| --- | --- |
| Green too short for a full queue | Raise $C$ — the lane holds more than you told it |
| Green too long overall | Lower $C$, or raise $s$ (faster discharge, smaller $h$) |
| Every cycle reports oversaturation | $C$ is set below what the lane really holds |
| Never reaches $G_{\max}$ | $S$ never reaches $C$; the lane is shorter than configured, or detection is missing vehicles |
| Cycle too long for a demo | Cap $G_{\max}$ explicitly below $L + Ch$ and accept oversaturation, or lower $G_B$ |
| Signal changes too often | Raise $G_{\min}$ and $G_B$ |
| Green time jitters between cycles | Increase $W$ (more smoothing, slower response) |
| Slow to react to a new queue | Decrease $W$ |
| Approach skipped while a car is present | Detection problem, not tuning — run `diagnose.py` |
| Band label disagrees with what you see | Recalibrate $C$ from actual lane capacity |

Recalibrating for a different scale: $L$ and $s$ are the only constants tied to physical
vehicle behaviour. Doubling $s$ halves every green time while preserving all ratios.

---

## 9. Verification

- **State machine:** driven by a synthetic clock, asserting the exact interval sequence and
  each duration to the millisecond. No `sleep()`, no watching LEDs.
- **Grant function:** tested as a pure function of $S$ across the table in §3.3, including
  both clamps, the skip threshold, and the `UNKNOWN` path.
- **Demand estimator:** fed known count sequences containing dropped frames to confirm the
  median suppresses single-sample noise.
- **Safety invariant:** asserted on every output application — no two conflicting approaches
  ever show green or amber together.
- **End to end:** `SimulatedSource` reproduces surges, saturation and empty-lane cases
  repeatably, which is impractical by hand.
