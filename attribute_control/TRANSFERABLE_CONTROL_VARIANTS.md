# Transferable continuous-control variants

The opt-in switch is:

```bash
TRANSFERABLE_CONTROL_VARIANT=v_A1  # none, v_A1, v_A1_Dual, v_A2, v_B1, v_C1, v_D1
```

The original V6/V7 behavior is unchanged when the value is `none`.
The primary setting is V7 (`t5_attribute_three_branch`) with
`ATTRIBUTE_TOKEN_MASKING=1`. V6 (`t5_three_branch`) is also supported and
uses the pooled full-prompt tokens as its routing condition.

## Shared objective

Every variant uses a shared text-conditioned network rather than an
attribute-ID lookup table. For V7, the routing condition is `E(a)`, and the
resulting residual is finally multiplied by the attribute token mask. This
keeps non-attribute text tokens unchanged and permits inference on unseen
attribute strings.

## Variants

- `v_A1`: predicts an attribute-conditioned odd temperature `tau(a)`.
  The odd response is anchor-normalized; the even response remains the V7
  square-root curve.
- `v_A1_Dual`: retains the adaptive odd temperature and additionally predicts
  an attribute-conditioned even curvature `p(a)`. It uses the
  anchor-normalized response `c_e * q(lambda) ** p(a)`, with
  `p(a) in [0.5, 2.0]` by default. The predictor starts at `p(a)=1`, so its
  initial even response matches the original square-root curve.
- `v_A2`: predicts convex weights over three shared odd scale functions
  (linear, tanh, signed-log) and three shared even functions (quadratic,
  square-root, saturating exponential). It starts close to the original
  tanh/square-root response.
- `v_B1`: uses dense semantic routing over shared direction and strength
  basis banks. Scale functions remain the original fixed V7 functions.
- `v_C1`: changes B1 to Top-k sparse semantic routing to reduce negative
  transfer between heterogeneous attributes.
- `v_D1`: combines A2 shared scale-function routing with C1 sparse semantic
  basis routing.

By default the semantic bank has 8 bases and Top-2 routing. Each basis rank is
`adapter_rank // basis_count`, so the total basis rank remains approximately
parameter-matched to one original V7 direction/strength branch.

## Compatibility constraints

- Supported base variants: `t5_three_branch` (V6) and
  `t5_attribute_three_branch` (V7).
- Transferable V7 requires `ATTRIBUTE_TOKEN_MASKING=1`.
- `TRANSFERABLE_CONTROL_VARIANT` and `HIERARCHICAL_PARITY_VARIANT` cannot
  be enabled together.
- Training and inference must use the same transferable variant and structural
  hyperparameters. For A1-Dual this includes `TRANSFERABLE_EVEN_POWER_MIN`,
  `TRANSFERABLE_EVEN_POWER_MAX`, and `TRANSFERABLE_EVEN_POWER_INIT`.
  Strict checkpoint loading detects architecture mismatches.

