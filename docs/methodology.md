# Methodology

Notation: input `X ∈ R^{T×D}` (time × channels), standardised per channel to `Z`. Boundary `t`
separates samples `t−1` and `t`; left window `L_t = Z[t−w : t]`, right window `R_t = Z[t : t+w]`,
valid for `w ≤ t ≤ T−w`.

## 1. Detector

Per channel `j` and window `W`:

```
φ_j(W) = [ mean(W_j),  ½·log(var(W_j) + ε),  ½·log(mean(ΔW_j²) + ε) ]
e(W)   = φ(W) · P,     P = diag(1/σ)            (optionally · C^{-1/2}, whitening)
```

`σ` is the robust spread (1.4826·MAD) of `φ(W_s) − φ(W_{s−w})` over all windows in the recording, so
each coordinate of `e(L_t) − e(R_t)` is ≈ N(0, 1) when nothing changes.

Per-feature evidence `c_f(t) = (e_f(L_t) − e_f(R_t))²` is aggregated by

```
mean:       d(t) = (1/F) Σ_f c_f(t)
smooth-max: d(t) = (1/β) · log( (1/F) Σ_f exp(β · c_f(t)) ),   β = 0.5   (default)
```

The smoothed profile is `s(t) = mean_{o ∈ O(t)} d(t+o)`, with `O(t)` the offsets in `[−h, h]` that are
valid boundaries. The boundary is `τ = argmax_t s(t)`.

The explained quantity is `S(Z) := s(τ)` as a function of `Z` with `τ` fixed. Its gradient is
derived by hand (chain rule through `c_f`, `P`, the three statistics) and checked against central finite
differences in `tests/test_core.py` for all aggregation/whitening/change-type combinations.

## 2. Attribution

References `B`: `no_change` (each channel held at its mean over `[τ−w, τ)`) and `zeros` (series mean).
Both give `S(B) = 0`.

- **Integrated Gradients**: `A = (Z − B) ⊙ (1/m) Σ_i ∇S(B + α_i(Z − B))`, midpoint rule,
  `α_i = (i + ½)/m`, `m = 64`.
- **Gradient × Input**: `A = (Z − B) ⊙ ∇S(Z)`.
- **Occlusion**: `a_j = S(Z) − S(Z with channel j := B_j)`.

Channel score: `signed` = `Σ_t A_{t,j}` (default) or `abs` = `Σ_t |A_{t,j}|`.

**Completeness gap** = `|Σ A − (S(Z) − S(B))| / |S(Z) − S(B)|`.

**Shift invariance.** For constant `B`, every statistic along the path `B + α(Z − B)` is independent of
the constant (means differ by `α(m_L − m_R)`, variances scale by `α²`). So the path, and the signed channel
totals, are identical for any constant reference.

## 3. Faithfulness

For ranking `r` and budget `k` (top set `K`):

```
deletion(k)  = (S(Z) − S(Z with K := B_K)) / (S(Z) − S(B))
insertion(k) = (S(B with K := Z_K) − S(B)) / (S(Z) − S(B))
```

Compared with `n = 30` uniformly random orderings at the same `k` (same model, same `τ`):
advantage = method − mean(random); empirical p = `(1 + #{random ≥ method}) / (n + 1)`.

With the `mean` aggregation and no whitening, `S` is additive over channels, so deletion and insertion
coincide exactly. With smooth-max they differ.

## 4. Agreement with ground truth (synthetic only)

`precision@k = |top-k ∩ affected| / k`, with `k` = number of affected channels. Reported at the detected
boundary and at the true boundary ("oracle") to separate explanation quality from detection error.
Agreement and faithfulness answer different questions: a faithful explanation of a model that relies on
the wrong channel should *not* agree with the ground truth.

## 5. Signal diagnostics (model-free)

On `L = Z[τ−w, τ)`, `R = Z[τ, τ+w)` per channel:

| Diagnostic | Definition |
|---|---|
| mean_shift | `(m_R − m_L) / sqrt((s_L² + s_R²)/2)` |
| variance_log_ratio | `log(s_R / s_L)` |
| corr_change | mean over other channels of `|corr_R − corr_L|` |
| persistence | share of `R` outside `m_L ± 2 s_L` (≈ 0.05 if nothing changed) |
| wavelet_energy_log_ratio | `log` ratio of multi-level Haar detail energy (high-frequency content) |

## 6. Synthetic data

`D` channels = shared AR(1) latent factors (φ ∈ [0.3, 0.8]) × loadings + per-channel seasonality
(period 8–30) + Gaussian noise, then heterogeneous scales/offsets. One change at `τ ∈ [0.35T, 0.65T]` in
`n_affected` channels, sized relative to each channel's own spread:

- `mean_shift`: +/−(1–2)·SD step
- `variance`: noise × (2.5–4)
- `frequency`: seasonal period ÷ (3–5) and amplitude × (2–3)
- `drift`: +/−(1–2)·SD reached by a 40-sample ramp

## 7. Online (streaming) mode

Let `h = smoothing // 2`. After sample `t` arrives, boundary `b = t − w − h` has both windows and all
smoothing offsets available, so `s(b)` is computed exactly as offline (a test checks equality).

- **Calibration** on the warm-up `W` (default 600 samples): noise scales `σ` with pooling
  `log σ_f ← ½ log σ_f + ½ median_{same type} log σ`. Threshold `θ = median + κ · 1.4826·MAD` of
  out-of-sample smoothed scores (fit on one half of `W`, score the other, both ways). `κ` = sensitivity
  (default 6).
- **Alarm**: first `b` with `s(b) > θ` outside the refractory period; after `w/2` more boundaries,
  `τ̂ = argmax s` over `[b₀ − w/2, b]`. Explanation uses the buffer `[τ̂ − 2w − h, t)`.
- **Adaptation**: data `[τ̂, τ̂ + R)` (R = 6w) gives new scales `σ'` in the original standardisation;
  `σ ← max(σ, σ')`. Alarms are suppressed until `τ̂ + R`.
- **Evaluation**: alarms matched one-to-one to true changes within 50 samples; delay = alarm sample −
  true change; false alarms reported per 1,000 post-warm-up samples.
