# Rattle Formal Verification Pilot (`quantfactor-ai`)

> **Disclaimer:** These `.rt` / `.antt` files are **uncompiled experimental stubs** following `anthropics/rattle` research-preview syntax (x86-64 Linux only, unmaintained research preview). For high-speed portfolio optimization and factor preprocessing, use the zero-dependency Rust engine in `../rust/`.

## Verified Invariant Targets

1. **Box-Constrained Simplex Bounds (`clamp_weight_bps`)**: Guarantees every factor/asset weight lies strictly within `[lower_bps, upper_bps]`.
2. **Turnover-Capped Rebalancing (`turnover_cap_step`)**: Guarantees single-period weight change never exceeds `max_step_bps` and moves monotonically toward target.
3. **Threshold Rebalance Band (`rebalance_triggered`)**: Exact integer basis-point drift trigger without floating-point edge ambiguity.
