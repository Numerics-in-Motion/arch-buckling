# The Arch Doesn't Snap. It Goes Sideways.

Someone asked, under a bridge-comparison video, whether the arch could snap
through — the crown dropping straight down and the whole rib turning inside
out. This is the answer, and the code that produced it.

**It doesn't.** The arch does have a global instability, and on flat enough
arches it is what governs. But the shape it collapses into is
**antisymmetric**: one half of the rib rises while the other half falls. Not a
symmetric drop. A lean.

```
python -m pip install -r requirements.txt
python reproduce.py                    # ~2 minutes
python reproduce.py --no-plot          # numbers only
python reproduce.py --imperfections    # also measure the knock-down
```

Everything is plain NumPy in one file, re-derived from scratch. It imports
nothing from the project that produced the video.

---

## What is held fixed

| | |
|---|---|
| Span | 10.0 m |
| Supports | pinned at **both** ends |
| Rib | 24 straight frame segments on a parabola |
| Load | one point load at the crown, downward |
| Steel | **0.050000 m³ in every case** |
| Section | solid circular, `I = A²/4π` |
| E, σ_f | 200 GPa, 250 MPa |
| **Only variable** | **the rise** |

Both ends are pinned on purpose. A roller at one end would not develop the
horizontal thrust that makes an arch an arch, and the comparison would not be
about arch behaviour at all.

**Equal volume is not equal area.** A deeper arch is a longer rib, so holding
the steel fixed makes its members slightly thinner — 0.004999 m² at the
flattest down to 0.004627 m² at the deepest, with `I` and the section modulus
following. That is the honest version of "the same material". It does not hold
the stiffness constant, which nothing could.

---

## The result

| rise ÷ span | rise (m) | governs | load (N) |
|---|---|---|---|
| 0.009 | 0.090 | **buckles** | **5,100** |
| 0.015 | 0.150 | **buckles** | **10,500** |
| 0.024 | 0.240 | the steel gives out | 14,700 |
| 0.033 | 0.330 | the steel gives out | 16,350 |
| 0.045 | 0.450 | the steel gives out | 17,700 |
| 0.090 | 0.900 | the steel gives out | 19,500 |
| 0.135 | 1.350 | the steel gives out | 19,350 |
| 0.180 | 1.800 | the steel gives out | 18,750 |

**The governing mode switches between rise ÷ span of 0.015 and 0.024.** Below
it the arch is flat enough to go unstable. Above it a member reaches its stress
limit first and the arch never gets the chance.

That is a bracket, not a located value. Nothing here refines the grid around
the answer after seeing it.

### And the shape, at every rise

| | |
|---|---|
| Symmetry about midspan | **−1.000** — perfectly antisymmetric |
| Nodes participating | 16.0 to 17.6 of 25 — the whole rib, not one joint |
| Rotation share of the mode | 5–7% — a translation mode, not a hinge |
| Projection onto the load | **2.8 × 10⁻¹³ to 2.7 × 10⁻¹¹** |

---

## Why that last number decides it

At the critical point the tangent stiffness loses a direction. That direction
is the collapse shape. Project it onto the load:

* **along the load** → the structure gives way where it is being pushed, the
  load can go no higher, and it falls. That is snap-through.
* **at right angles** → a second equilibrium branch crosses the fundamental
  path without the load doing any work along it. The load keeps climbing and
  the structure leaves sideways.

A snap-through scores 0.1 to 1 on that test. These arches score 10⁻¹¹ or
smaller.

**The threshold is not chosen.** A pin-pin Euler column, whose instability is a
textbook bifurcation, is run through the same test and scores **8.0 × 10⁻¹⁶**.
That is the floor, and the threshold sits three orders of magnitude above it.

---

## Why there are two solvers

A load-controlled solver raises the load and stops at the step where the
tangent stiffness goes singular. It therefore stops **at** the critical point,
so the load is still rising in every history it can record. Ask such a history
whether the load peaked and it can only answer no — for every structure,
whatever the truth. **The first version of this study did exactly that**, got
the same answer for all eight arches, and printed it as a measurement.

The second solver drives the crown by a prescribed displacement and solves for
the **load** as an unknown. The augmented system stays non-singular where the
tangent does not, so the path goes through the critical point and the critical
eigenvector can be read.

Same mechanics — same internal force `g(u) = K₀u + ΣKg(N(u))u` — different
control, and a Newton root-finder with the analytically differentiated
Jacobian, a tangent predictor and a backtracking line search.

---

## Validation

Every one of these runs at the top of `reproduce.py`, and it refuses to
produce a number if any fails.

| Gate | Demands | Result |
|---|---|---|
| Jacobian | analytical `dg/du` = central difference | **3.34 × 10⁻¹¹** |
| Euler, load control | reproduces `π²EI/(KL)²` | **0.10 %** |
| Euler, displacement control | reproduces it too, independently | **0.20 %** |
| Classifier calibration | a *known* bifurcation scores near zero | **8.0 × 10⁻¹⁶** vs a 10⁻³ threshold |
| Imperfect column | approaches P_E **from below**, monotonically | 0.9896 → 0.6944 × P_E |
| Driver agreement | the two solvers agree on every arch that has a critical point | **worst 0.78 %** |
| Equal steel | identical volume in every arch | 0.050000 m³ |

The Jacobian gate matters more than it looks: the path, the critical point and
the eigenvector are all found by Newton steps taken with that matrix. If it
were wrong, Newton would converge to states that are not equilibrium and the
shape this whole study reports would be fiction.

---

## Imperfections, measured rather than apologised for

`python reproduce.py --imperfections`

A perfect structure bifurcates; a real one does not. The nodes are moved along
the critical mode by a stated amplitude, which removes the bifurcation and
leaves a smooth path with a load peak.

**The machinery is checked first on a case with a known answer.** An elastic
imperfect column has no bifurcation at all, and its load approaches the Euler
load from below without reaching it — further below the more crooked it is:

| imperfection | peak ÷ P_E |
|---|---|
| L/5000 | 0.9896 |
| L/2000 | 0.9478 |
| L/1000 | 0.8596 |
| L/500 | 0.6944 |

Then the arches, as a fraction of the perfect arch's critical load:

| rise ÷ span | span/2000 | span/1000 | span/500 | span/200 |
|---|---|---|---|---|
| 0.009 | 0.868 | **0.760** | 0.601 | 0.392 |
| 0.015 | 0.901 | **0.816** | 0.676 | 0.431 |

**A flatter arch is far more imperfection-sensitive.** Ten millimetres out of
true on a ten metre span takes **24%** off the flattest one.

No knock-down factor is asserted anywhere. These are runs.

---

## Limitations

**This is a second-order (P-Delta) elastic analysis.** The elastic stiffness is
built once from the undeformed node positions and members are never
re-oriented. So it:

* **can** find a buckling load and the mode shape that goes with it, while the
  member chords stay near where they started;
* **cannot** follow the collapse afterwards, because it has no large-rotation
  kinematics to follow it with.

Every row therefore carries the largest member chord rotation reached, and
anything past 0.05 rad is marked as outside the method rather than quietly
used. Every governing load above is between **0.014 and 0.022 rad** — inside,
with room.

Also not modelled: out-of-plane buckling (in-plane only), any load position or
direction but the one, material nonlinearity beyond the failure check, and real
connections.

### Two disclosures

**Two arches are excluded from the driver comparison, and `reproduce.py` prints
why.** At rise ÷ span 0.006 (an out-of-grid probe) and 0.180, the load-raising
solver never reaches a critical point: its fixed-point iteration gives up while
the smallest eigenvalue is still +4,644 and +29.9 respectively. Comparing a
genuine crossing against a step where a solver quit measures nothing, so those
rows are named and left out rather than averaged in. An earlier version of this
study reported the first as "two different critical states 15.7% apart" — that
was wrong, and instrumenting the driver is what showed it.

Silently dropping a row because its numbers are awkward is a worse fault than
the awkward numbers, so the rows stay in `results.json` with their reasons.

**"If the steel could not fail" is not a margin.** `results.json` records an
instability load for the deep arches computed with the failure check switched
off. It is the same perfectly elastic model with one test disabled — not a
safety factor, not a reserve strength, and not a load any real arch could
reach. An earlier draft of this study quoted the ratio of those two numbers as
a margin narrowing from 5.25× to 1.22×. That framing is withdrawn.

---

## Files

| | |
|---|---|
| `reproduce.py` | everything — geometry, both solvers, the gates, the sweep |
| `requirements.txt` | NumPy, and Matplotlib for the figure |
| `results/results.json` | every number this run produced |
| `results/arch_buckling.png` | the governing load per rise, and the projection test |

If something in here is wrong, please say so. That is the most useful thing you
can send back.
