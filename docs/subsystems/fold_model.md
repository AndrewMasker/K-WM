# Fold model F

F writes the step's sample tokens into P's prediction. It is the only place the state changes after P, and it never sees the observation, so every bit that reaches K from O passes through the priced picks in S.

$$
\mathbf{K}_{t+1} = \mathcal{F}(\hat{\mathbf{K}}_{t+1}, \mathbf{Q}_{t+1}, \mathbf{S}_{t+1})
$$

## Inputs and outputs

| | Shape | Notes |
| --- | --- | --- |
| In: K̂ₜ₊₁ | N_k × d | P's prediction |
| In: Qₜ₊₁ | N_s × d | The slots, used as each sample's identity |
| In: Sₜ₊₁ | N_s × n_g × n_c | One-hot picks, from π in the real loop or π̂ in imagination |
| Out: Kₜ₊₁ | N_k × d | Normalized |

## Stages

1. **Embed.** Each sample becomes s̃ʲ = qʲ + Σ_g Eᵍᵀ sʲ'ᵍ, a lookup per group summed and added to its slot (see [samples.md](samples.md)).
2. **Attend.** Each predicted knowledge token queries the embedded samples by cross-attention and adds the result as a residual.
3. **Mix.** A self-attention layer over the knowledge tokens lets them pass the update between each other.
4. **Normalize** each token, as after P's update.

With no positional embeddings, F is permutation-equivariant over K and permutation-invariant over S, so either set can be resized. Zero-initializing the residual projections makes "fold changes nothing" the starting point; the real loop's need for C's samples to land is what moves it off that point.

## Two properties that carry the method

- **F never sees the observation.** K̂, Q and the embedding tables carry nothing from O, so K depends on O only through the picks, and every bit that enters is priced by the KL.
- **One F for both loops.** The real loop and imagination fold their samples with the same F. Imagined states then come from the same map the real loop trains, and F must use its samples in imagination because the real loop needs them to land. Two separate fold functions would lose both properties.

## Training signals

F has no loss of its own. It is trained by everything downstream of the folded state:

- **L_rec** on D(Kₜ₊₁), the main signal.
- **L_roll**, through the imagined folds.
- **L_prop** and **L_var** on the knowledge tokens.

## Failure mode: the fold ignores its samples

F can learn to pass K̂ through almost unchanged. Imagined rollouts then stop branching, and C's corrections stop landing. The guard is structural (one F for both loops), and the check is the fold-sensitivity diagnostic: fold one K̂ with several different samples, decode each, and confirm the decoded observations differ (see [diagnostics.md](diagnostics.md)).

## Interface

```python
class Folder(nn.Module):
    def forward(self, k_hat, slots, picks) -> Tensor:
        """Returns K of shape (B, N_k, d). Takes no observation argument."""
```

## Open questions

- Depth: one cross-attention and one self-attention layer to start, more if fold sensitivity stays low.
- Uncertainty after the fold: a confident pick and a lucky draw look the same once folded. Folding π itself is ruled out, since it would bring the observation in unpriced. Options in the overview: M belief particles, or a coarsely quantized, priced entropy per group folded beside its sample.
