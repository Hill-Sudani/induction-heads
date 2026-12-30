# Induction Heads From First Principles

## 1. Scope and headline result

This project is a small-scale reproduction of the induction-head mechanism
reported by Anthropic researchers in:

1. Nelson Elhage et al., [A Mathematical Framework for Transformer
   Circuits](https://transformer-circuits.pub/2021/framework/index.html),
   Transformer Circuits Thread, December 22, 2021.
2. Catherine Olsson et al., [In-context Learning and Induction
   Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html),
   Transformer Circuits Thread, March 8, 2022.

The narrow algorithm under study is:

```text
Earlier in the context:  [A][B]
Later in the context:    [A][?]
Predicted continuation:      [B]
```

The final two-layer model learned the intended content-based mechanism. On
16,384 held-out associative-recall examples it reached 99.98% accuracy. A
layer-0 head attended to the previous token with probability 0.988, while all
four layer-1 heads attended to the correct induction source with probabilities
between 0.872 and 0.946.

The strongest evidence is not the heatmap. Zeroing all layer-1 heads, which here
means silencing the whole second layer, reduced accuracy from 99.98% to 0.09%. Zeroing the layer-0 previous-token
head reduced accuracy to 25.45% and reduced the later prefix-matching score
from 0.945 to 0.211. The one-layer model stayed at 25.62%, approximately the
best non-compositional strategy of selecting among the four values in context.

Not every requested hypothesis was cleanly positive:

- The pure task caused every layer-1 head to become induction-like, so there is
  no naturally non-induction layer-1 head. Layer-0 controls also support the
  residual pathway. Removing three induction heads cost 34.17 points and removing
  three control heads 33.08, so the matched comparison gives no evidence that the
  induction heads are special.
- OOD accuracy on 32 token IDs never used as inputs or targets was 43.75%.
  This is far above 3.125% vocabulary chance but below the declared 80%
  positive-generalization threshold. The project does not claim robust
  unseen-token algorithmic generalization.

That qualification is part of the result, not an apology attached to it.

## 2. What the synthetic task asks the model to do

### 2.1 Final evaluation task

Each example samples four random key/value associations:

```text
A -> B
C -> D
E -> F
G -> H
```

It then asks one randomly selected key:

```text
BOS [random prefix] SEP A B C D E F G H SEP E
                                                   target: F
```

The token IDs, pair order, query, and prefix length are independently resampled
for every example. All content tokens in one example are distinct.

This matters because a one-layer shortcut is blocked:

- A one-layer query at the final `E` can attend to the old `E`.
- The value stored at that position is still `E`, not the following `F`.
- The source position containing `F` cannot know it should match the current
  `E` unless an earlier layer has written "my previous token was E" into that
  position.

The loss mask selects only the answer after the final query. Random context
tokens do not contribute impossible-to-predict noise to the objective.

### 2.2 Why there is a 250-step warmup

Training directly on single-query associative recall has a coordination
problem: an early previous-token head and a later induction head are useful
only after both begin to form. In calibration, the model otherwise converged
to a local optimum that mixed the four context values uniformly.

The final fixed curriculum is:

```text
Steps   1-250: variable-prefix, variable-length repeated random sequences
Steps 251-700: randomized single-query associative recall
```

The warmup examples look like:

```text
BOS [prefix] SEP A B C D E SEP A B C D E
```

Loss applies on the repeated copy. Pattern length varies from 5 to 12 and
prefix length from 0 to 4, so one fixed positional offset does not solve the
whole distribution. The associative stage then removes the repeated-block
structure entirely. Every final result, attention score, ablation, architecture
comparison, and OOD test is measured on associative recall.

The curriculum is a deliberate difference from Anthropic's language-model
training and must be disclosed when describing the project.

## 3. Why PyTorch instead of another from-scratch NumPy network

The earlier NumPy neural-network project was an excellent place to implement
backpropagation manually because dense layers and elementwise activations make
the chain rule visible. Repeating that exercise here would move effort away
from the scientific question.

Attention creates several new implementation surfaces at once:

- four-dimensional tensors with batch, head, destination, and source axes;
- causal masks whose broadcasting must be exact;
- softmax derivatives through every source position;
- multiple residual paths between layers;
- per-head interventions after attention but before the output projection;
- checkpointed training and repeated evaluation over many controlled batches.

PyTorch is the right abstraction at this stage because autograd handles those
derivatives, optimized tensor operations make the experiment practical, and
the code can expose every attention matrix and every individual head output.
The project still implements the transformer block itself. It does not call
`nn.Transformer` or hide the computation behind a pretrained model.

No pretrained parameters or pretrained tokenizer are used. "From scratch"
here means that the attention projections, output projections, positional
vectors, and all learned behavior begin at random initialization.

## 4. Self-attention from first principles

### 4.1 Start with token vectors

Suppose a sequence has length `T`, and every token is represented by a vector
of width `d_model`. Stack the row vectors into:

```math
X \in R^{T \times d_model}
```

For one attention head, learn three projection matrices:

```math
W_Q \in R^{d_model \times d_head}
W_K \in R^{d_model \times d_head}
W_V \in R^{d_model \times d_head}
```

Then compute:

```math
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
```

`Q`, `K`, and `V` have one row per sequence position.

### 4.2 What query, key, and value mean

A useful database analogy is:

- A **query** says what the destination position is looking for.
- A **key** says what kind of information a source position contains.
- A **value** is the information moved if that source is selected.

The analogy is not the implementation. All three are learned vectors computed
from the residual stream.

For destination `i` and source `j`, the raw compatibility score is:

```math
s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_head}}
```

A large positive dot product means the destination query and source key match.
Division by `sqrt(d_head)` keeps score magnitudes from growing with vector
width. Without it, softmax can become extremely saturated at initialization,
producing tiny or unstable gradients.

### 4.3 Causal masking

This is a decoder-only next-token model. Position `i` may read positions
`j <= i`, but not future positions `j > i`.

Before softmax, future scores are replaced by a very negative number:

```math
\tilde{s}_{ij} =
\begin{cases}
s_{ij} & j \le i \\
-\infty & j > i
\end{cases}
```

This ensures the model cannot cheat by reading the answer token to its right.

### 4.4 Softmax and weighted movement

Apply softmax over source positions for each fixed destination:

```math
a_{ij} =
\frac{\exp(\tilde{s}_{ij})}
{\sum_{k=1}^{T}\exp(\tilde{s}_{ik})}
```

Each row sums to 1. The output at destination `i` is:

```math
o_i = \sum_{j=1}^{T} a_{ij}v_j
```

In matrix form:

```math
A = softmax((QK^T)/sqrt(d_head) + causal_mask)
O = AV
```

The attention matrix `A` answers "where did this head read?" The values and
output projection answer "what information did it move, and how did that
change logits?" This distinction is why attention visualization alone is not
a causal explanation.

### 4.5 Multiple heads and the residual stream

Four heads perform this computation independently. Their outputs are
concatenated and projected:

```math
MHA(X) = concat(O^1, O^2, O^3, O^4) W_O
```

The block uses a residual connection:

```math
X_{next} = X + MHA(X)
```

The residual stream is a shared communication channel. A layer-0 head writes a
vector into it; layer-1 query, key, and value projections can read that vector.
This cross-layer communication is the heart of composition.

### 4.6 Positional information in this model

The project uses "shortformer" positions:

```math
Q = (X + P)W_Q
K = (X + P)W_K
V = XW_V
```

Position vectors affect where a head attends but are not placed into values or
the persistent residual stream. There are no MLPs, LayerNorms, or projection
biases. This attention-only simplification is close to the toy-model regime
used to study induction circuits and makes the learned paths easier to inspect.

### 4.7 Output logits

After the last residual update, logits are produced with the same fixed token
matrix used for input embeddings:

```math
logits = X_final E^T
```

Training IDs 3-34 and OOD IDs 35-66 have disjoint fixed random vectors. OOD
logits are masked during training, so OOD token rows receive no target or
negative-class gradient. Tying and freezing token vectors makes copying to an
unseen output ID possible in principle, but the measured result shows it is
not sufficient for robust generalization.

## 5. What an induction head is

An induction head is the later head in a cross-layer circuit that performs
pattern completion. For:

```text
... A B ... A
```

it attends from the final `A` to the earlier `B` and copies information that
raises the next-token logit for `B`.

Calling only the later head "the induction head" is conventional shorthand.
The minimal **induction circuit** contains:

1. a previous-token head in an earlier layer;
2. K-composition into a later head;
3. a later OV path that copies the attended token toward its output logit.

Induction heads became an important interpretability result because they are a
small transformer circuit with a concrete algorithm, identifiable internals,
behavioral consequences, and testable counterfactuals. They are a bridge
between saying "the network has a useful feature" and specifying how learned
components execute a computation.

## 6. K-composition step by step

Use the sequence:

```text
position:   ...  j-1  j   ...  i
token:           A   B        A
```

The model must predict `B` after position `i`.

### Step 1: layer 0 creates a previous-token feature

At position `j`, whose token is `B`, the layer-0 previous-token head attends to
position `j-1`, whose token is `A`. Its output is added to the residual stream
at `j`.

The residual at `j` now contains both:

- the current token identity, `B`;
- information written from the previous token, `A`.

### Step 2: layer 1 reads that feature into its keys

The layer-1 key projection reads the layer-0 write at every source position.
The key at position `j` can now mean:

```text
"The token before me was A."
```

This is K-composition: a previous head changes information consumed by a later
head's `W_K`.

### Step 3: the current token supplies the query

At position `i`, the current token is `A`. The layer-1 query can represent:

```text
"Find a source whose previous token was A."
```

Its dot product is therefore largest with the key at position `j`.

### Step 4: the induction head attends to B

Softmax places most attention on source `j`, which physically contains `B`.
The layer-1 value and output path moves `B`-related information to position
`i`, raising the next-token logit for `B`.

### Why one layer cannot implement this circuit

In layer 0, a source key is computed before any attention head has written
information from adjacent tokens into that source. A key at `B` can depend on
`B` and position, but not on the fact that `A` came immediately before it.

A one-layer head can:

- match the final `A` to the earlier `A`, but then reads the value at `A`;
- use a fixed positional offset, but the randomized pair and prefix positions
  make the correct offset vary independently;
- mix the four value positions and guess one, which gives about 25% accuracy.

It cannot content-address "the position after the matching A" in one attention
operation. A second layer provides the required intermediate write.

## 7. Evidence ladder

The project deliberately separates four levels of evidence:

| Evidence | Question answered | Limitation |
|---|---|---|
| Behavioral accuracy | Can the model solve the task? | Does not reveal how |
| Attention score/heatmap | Does a head read the predicted source? | Correlational |
| Zero ablation | Does removing the component change behavior? | Can be confounded by redundancy/distribution shift |
| Depth and pathway tests | Is the proposed cross-layer structure necessary? | Still specific to this trained model and task |

The conclusion should rely on the whole ladder, not one attractive heatmap.

## 8. Training dynamics and the phase-change diagnostic

### 8.1 Operational definition

After calibration, the following criterion was frozen before the final
reported run:

> After the last logged measurement below 20% accuracy, the stage must reach
> 80% within 200 optimization steps and gain at least 10 percentage points in
> one 25-step logging interval.

This criterion avoids making the decision depend on how long training is
allowed to continue after convergence. It is an operational abruptness test,
not a claim about a thermodynamic phase transition.

### 8.2 Measured result

| Stage | Transition start | First >=80% | Width | Largest interval jump | Detected? |
|---|---:|---:|---:|---:|---|
| Repeated-sequence warmup | 125 | 250 | 125 steps | 19.41 points | Yes |
| Associative recall | 325 | 475 | 150 steps | 14.65 points | Yes |

The two-layer associative accuracy rose from 32.81% at step 375 to 83.40% at
step 475, while the best content-based induction score rose from 0.290 to
0.623. It reached 99.96% final accuracy.

The one-layer model never reached 80% in either stage. Its final associative
accuracy was 25.71%.

The two-layer model does not keep the warmup skill. Its accuracy on exact repeated
sequences was 85.6% at the end of the warmup (step 250), fell to 19.8% at step 300 when
the task changed, and recovered only to 47.2% by step 700.

The training plot is:

![Two-layer training dynamics](artifacts/plots/two_layer_training.png)

## 9. Correlational attention evidence

The prefix-match score is the mean attention probability:

```text
destination: current query token A
source:      value B immediately after the earlier matching A
```

Measured two-layer scores:

| Head | Induction score | Previous-token score |
|---|---:|---:|
| L0H0 | 0.0395 | 0.1839 |
| L0H1 | 0.0015 | **0.9882** |
| L0H2 | 0.0469 | 0.0306 |
| L0H3 | 0.0014 | 0.0479 |
| L1H0 | **0.9464** | 0.2879 |
| L1H1 | **0.9320** | 0.2667 |
| L1H2 | **0.8725** | 0.2904 |
| L1H3 | **0.9136** | 0.2967 |

All four later heads are induction-like. This is plausible because the final
task contains almost no incentive for a different layer-1 specialization.

![Attention patterns for every head](artifacts/plots/two_layer_all_heads_attention.png)

The red square marks the correct content-defined source for the displayed
query. The aggregate score over 8,192 examples is stronger evidence than this
single visual example, but both remain correlational.

## 10. K-composition diagnostics

For an earlier head, define its value-output map as `W_OV`. For a later head,
the project reports:

```math
proxy_K = ||W_OV W_K||_F / (||W_OV||_F ||W_K||_F)
```

and analogous Q/V values. This is a normalized subspace-overlap proxy, not the
full corrected composition metric from Elhage et al. The original article
contains a correction to an early composition figure, so this project labels
the proxy conservatively.

For previous-token head `L0H1`:

| Pair | Q proxy | K proxy | V proxy |
|---|---:|---:|---:|
| L0H1 -> L1H0 | 0.092 | **0.373** | 0.050 |
| L0H1 -> L1H1 | 0.100 | **0.379** | 0.047 |
| L0H1 -> L1H2 | 0.123 | **0.355** | 0.053 |
| L0H1 -> L1H3 | 0.090 | **0.348** | 0.054 |

The K proxies are about three to eight times the Q/V proxies. More importantly,
zeroing `L0H1` causally lowers the later induction pattern from 0.945 to 0.211
and accuracy from 99.98% to 25.45%. The weight proxy supports the mechanistic
story; the intervention supplies the stronger evidence.

## 11. Causal ablation methodology

### 11.1 Exact intervention

For a selected head:

1. compute its attention probabilities normally;
2. compute `head_output = attention @ V`;
3. replace that head output by an all-zero tensor;
4. continue through the shared output projection, residual addition, later
   layers, and unembedding without retraining.

The zeroing happens before the multi-head output projection. All conditions use
the same 16,384 deterministic held-out associative-recall examples. This makes
each result a paired test over identical inputs.

Zero ablation asks, "What would this trained network do if this message were
removed?" It does not ask what a retrained network could compensate for.

### 11.2 Results

| Condition | Ablated heads | Accuracy | Loss | Accuracy drop |
|---|---|---:|---:|---:|
| Full model | none | 99.98% | 0.0011 | 0.00 points |
| All induction heads | L1H0,H1,H2,H3 | **0.09%** | 3.6258 | **99.89 points** |
| Three induction heads | L1H0,H1,H2 | 65.81% | 1.3243 | 34.17 points |
| Three control heads | L0H0,H2,H3 | 66.90% | 1.3668 | 33.08 points |
| Induction L1H0 | L1H0 | 99.26% | 0.0396 | 0.72 points |
| Induction L1H1 | L1H1 | 99.48% | 0.0311 | 0.51 points |
| Induction L1H2 | L1H2 | 99.68% | 0.0179 | 0.30 points |
| Induction L1H3 | L1H3 | 99.01% | 0.0497 | 0.98 points |
| Control L0H2 | L0H2 | 99.32% | 0.0252 | 0.66 points |
| Control L0H3 | L0H3 | 91.36% | 0.3187 | 8.62 points |
| Control L0H0 | L0H0 | 93.93% | 0.3454 | 6.05 points |
| Previous-token partner | L0H1 | **25.45%** | 2.5923 | **74.54 points** |

The two sets of three heads were picked by a rule (the first three suspected heads, the
three least specialized others). All eight possible sets, on the same examples, from
`scripts/all_triples.py`:

| Heads removed | Accuracy | Heads removed | Accuracy |
|---|---:|---|---:|
| L1H0,H1,H2 | 65.81% | L0H0,H1,H2 | 13.43% |
| L1H0,H1,H3 | 63.64% | L0H0,H1,H3 | 13.60% |
| L1H0,H2,H3 | 78.57% | L0H0,H2,H3 | 66.90% |
| L1H1,H2,H3 | 73.13% | L0H1,H2,H3 | 24.96% |

### 11.3 What this does and does not show

Strong conclusions:

- The second layer is necessary for this trained model. With it silenced, the model
  answers with the query token itself in 97.4% of cases, hence an accuracy below
  chance. Because every layer-1 head is an induction head, this says nothing about
  which heads in the layer matter.
- The `L0H1` previous-token write is necessary for most of the behavior.
- Removing `L0H1` destroys the later content-matching attention pattern, which
  supports the proposed cross-layer pathway.

Mixed conclusion:

- Individual layer-1 heads are highly redundant.
- The three layer-0 controls are not inert; together they hurt almost as much
  as three layer-1 induction heads. Two individual controls hurt more than any
  one induction head.
- Therefore this run does **not** support the stronger statement "only the
  visually identified heads matter and arbitrary other heads do not." It
  supports necessity of the second layer and of the previous-token head
  inside a broader distributed residual computation.
- The controls are imperfect. They sit in layer 0, upstream of the induction heads, so
  removing them can also hurt by disturbing the induction heads' input: the best
  induction score falls from 0.945 to 0.527.

This is precisely why control ablations matter. Without them, the same numbers
could have been described much too confidently.

## 12. One layer versus two layers

Both models use the same:

- token and positional protocol;
- `d_model=64`;
- four heads of width 16;
- attention-only shortformer blocks;
- batches, optimizer, learning rate, seed, and 700-step curriculum;
- final associative-recall evaluation examples.

Only the number of attention layers changes.

| Model | Accuracy | Loss | Best induction score | Best layer-0 previous score | Phase detected? |
|---|---:|---:|---:|---:|---|
| 1 layer | 25.62% | 1.7964 | 0.216 | 0.094 | No |
| 2 layers | 99.98% | 0.0012 | 0.946 | 0.988 | Yes |

The one-layer accuracy is not vocabulary chance. It can identify the four
context value positions, mix their values, and select one at roughly 25%.
What it cannot do is bind the current key to the correct following value.

Calling the one-layer induction score 0.216 "no attention at all" would be
wrong. It reflects positional and candidate-set structure. It is below the
0.35 head-identification floor, does not accompany a previous-token head, and
does not produce task success.

![Architecture comparison](artifacts/plots/architecture_comparison.png)

## 13. OOD token generalization

### 13.1 Protocol

- Training content IDs: 3-34.
- OOD content IDs: 35-66.
- OOD IDs never appear as training inputs or targets.
- OOD logits are masked out of the training softmax.
- Both sets use fixed random token vectors drawn before training.
- Task structure, sequence lengths, and evaluation code are identical.
- Positive generalization was defined as at least 80% OOD accuracy.

### 13.2 Result

| Split | Accuracy | Loss | Best induction score | Previous-token score |
|---|---:|---:|---:|---:|
| Train-ID held out | 99.98% | 0.0012 | 0.945 | 0.988 |
| Unseen token IDs | **43.75%** | 2.2288 | 0.456 | 0.962 |
| Vocabulary chance | 3.125% | n/a | n/a | n/a |

The result is partial but negative under the declared 80% criterion.

Interpretation:

- The previous-token operation generalizes almost perfectly. It is mainly
  positional.
- Content matching and copying degrade sharply on unseen token vectors.
- Performance above chance indicates some transfer of the learned operation.
- Failure to reach 80% means the model did not learn a fully token-agnostic
  equality-and-copy rule across the whole embedding space.

The likely linear-algebra explanation is that 32 training vectors occupy only
part of a 64-dimensional embedding space. Q/K/OV maps can fit that training
subspace without behaving identically on unseen directions.

A positive result would have supported a stronger algorithmic claim: the same
learned maps implement equality matching and copying for arbitrary token
vectors from the encoding distribution. The actual result instead says the
algorithm is partly specialized to the training representation subspace.

## 14. Differences from Anthropic's original work

Represent this project as a **small synthetic reproduction inspired by and
testing the mechanism reported in Anthropic's published research**, not as a
replication of every original experimental condition.

Important differences:

1. Anthropic studied attention-only language models trained on natural
   language and later a broad model sweep. This project trains a tiny synthetic
   model on repeated sequences followed by associative recall.
2. This model has two layers, four heads per layer, width 64, no MLPs, no
   LayerNorms, and shortformer positional handling.
3. Token vectors are fixed and tied to the unembedding to make a strict
   disjoint-ID test possible. The original setup did not use this exact OOD
   protocol.
4. The curriculum was introduced after calibration exposed an averaging local
   optimum and a positional-stripe false positive.
5. Results are for one final seed, not a seed sweep or thousands of model
   checkpoints.
6. The phase criterion was frozen after calibration, not preregistered before
   any exploratory run.
7. All layer-1 heads specialize in induction here. Original language models
   have competing uses for heads and more varied specialization.
8. The weight composition values are simple normalized proxies. They are not
   the full corrected metric from the original framework.
9. OOD token generalization is mixed/negative, not a success claim.
10. Direct zero ablation establishes necessity in this trained model. It does
    not prove that no alternative network or retrained circuit can solve the
    task.

An accurate interview sentence is:

> I reproduced the canonical two-layer previous-token plus induction circuit
> in a tiny attention-only transformer on shortcut-resistant synthetic
> associative recall. I verified content-based attention, K-composition
> diagnostics, causal pathway ablations, and the one-layer limitation. The
> core result was strong, while random-head specificity was distributed and
> unseen-token OOD generalization was only partial.

## 15. Exact reproduction commands

Run commands from the repository root in PowerShell.

### 15.1 Existing workspace

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Expected: `7 passed`.

### 15.2 Fresh standard-CPython environment

The `C:\msys64` Python on this machine cannot install official PyTorch Windows
wheels. Use standard CPython 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install `
  --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### 15.3 Complete experiment

```powershell
.\.venv\Scripts\python.exe -m induction_heads.cli run-all `
  --steps 700 `
  --warmup-steps 250 `
  --batch-size 256 `
  --eval-interval 25 `
  --eval-batches 2 `
  --learning-rate 0.003 `
  --seed 42 `
  --device cpu `
  --artifact-dir artifacts
```

On this CPU-only environment, both training runs and all analyses take roughly
four to six minutes.

### 15.4 Train each architecture separately

```powershell
.\.venv\Scripts\python.exe -m induction_heads.cli train `
  --layers 2 --run-name two_layer `
  --steps 700 --warmup-steps 250 `
  --batch-size 256 --eval-interval 25 --eval-batches 2 `
  --learning-rate 0.003 --seed 42 --device cpu

.\.venv\Scripts\python.exe -m induction_heads.cli train `
  --layers 1 --run-name one_layer `
  --steps 700 --warmup-steps 250 `
  --batch-size 256 --eval-interval 25 --eval-batches 2 `
  --learning-rate 0.003 --seed 42 --device cpu
```

Expected final ranges:

| Metric | 2 layers | 1 layer |
|---|---:|---:|
| Associative accuracy | 99.5%-100% | 22%-30% |
| Associative loss | 0.000-0.020 | 1.6-2.1 |
| Best induction score | 0.85-0.98 | 0.15-0.30 |
| Best layer-0 previous score | 0.95-1.00 | below 0.15 |
| Phase diagnostic | both stages true | both stages false |

### 15.5 Attention visualization

```powershell
.\.venv\Scripts\python.exe -m induction_heads.cli visualize `
  --checkpoint artifacts\checkpoints\two_layer.pt `
  --artifact-dir artifacts --device cpu
```

Expected:

- `L0H1` previous-token score around 0.98-0.99;
- layer-1 induction scores around 0.87-0.95;
- `artifacts\plots\two_layer_all_heads_attention.png`;
- `artifacts\plots\two_layer_head_scores.png`.

### 15.6 Causal ablation

```powershell
.\.venv\Scripts\python.exe -m induction_heads.cli ablate `
  --checkpoint artifacts\checkpoints\two_layer.pt `
  --artifact-dir artifacts --device cpu
```

Expected:

- full model above 99.5%;
- all induction heads below 5%;
- previous-token partner around 20%-35%;
- individual induction ablations often remain above 98% because of redundancy;
- control effects are mixed and must not be described as inert.

### 15.7 Architecture comparison

```powershell
.\.venv\Scripts\python.exe -m induction_heads.cli compare `
  --one-layer artifacts\checkpoints\one_layer.pt `
  --two-layer artifacts\checkpoints\two_layer.pt `
  --artifact-dir artifacts --device cpu
```

Expected: approximately 25% versus approximately 100%.

### 15.8 OOD test

```powershell
.\.venv\Scripts\python.exe -m induction_heads.cli ood `
  --checkpoint artifacts\checkpoints\two_layer.pt `
  --artifact-dir artifacts --device cpu
```

Expected for seed 42:

- ID accuracy above 99.5%;
- OOD accuracy roughly 35%-55%;
- OOD induction score roughly 0.35-0.55;
- `positive_generalization: false`.

Different PyTorch versions, devices, or seeds can shift the exact transition
steps. A result outside these broad ranges deserves investigation rather than
being silently accepted.

## 16. What to verify manually

1. Open `src/induction_heads/model.py` and confirm the causal mask excludes
   `j > i`.
2. Trace one three-position attention calculation by hand: compute Q, K,
   scaled dot products, softmax, and the weighted value sum.
3. In a generated associative example, locate the final query `A`, find its
   earlier context `A`, and verify the stored induction source is the following
   `B`, not the earlier `A`.
4. Confirm `targets[query_position] == inputs[source_position]`.
5. Confirm the attention rows sum to 1 and future cells are exactly zero.
6. Inspect the all-head plot and verify `L0H1` follows the previous-token
   subdiagonal at context value positions.
7. Verify the layer-1 query attends to the context value after the matching
   key for several independently generated examples.
8. Read `two_layer_ablation.csv` and recompute at least one accuracy drop as
   `full_accuracy - ablated_accuracy`.
9. Confirm an output ablation leaves that head's attention pattern intact. It
   removes the message, not the softmax calculation.
10. Confirm ablating `L0H1` changes later layer attention scores. That is the
    cross-layer causal effect.
11. Check the one-layer checkpoint has exactly one block and the two-layer
    checkpoint has exactly two.
12. Verify OOD IDs never occur in a training batch and are masked from training
    logits.
13. Rerun one analysis with a different evaluation seed offset and check that
    conclusions are stable.
14. Try a new training seed. Treat seed sensitivity as a result to measure, not
    an inconvenience to hide.

## 17. Likely Interview Questions

### 1. What does self-attention compute?

Self-attention projects every residual vector into a query, key, and value.
For each destination, it takes scaled query-key dot products against all
allowed sources, applies softmax over sources, and returns a weighted sum of
source values. "Self" means queries, keys, and values come from the same
sequence. The attention matrix selects where to read; the value/output path
determines what gets moved.

### 2. Why are there separate Q, K, and V projections?

Selection and content movement are different jobs. Q and K create a learned
matching space, while V creates the information payload. A head can therefore
select a position because of one property and move a different property from
it. That separation is exactly what lets an induction head select a source
using "the previous token here matched my current token" and then copy the
source's current token.

### 3. Why divide attention scores by `sqrt(d_head)`?

If query and key components have roughly unit variance, their dot product
variance grows with `d_head`. Large logits make softmax nearly one-hot before
the model has learned anything, which can make gradients small or unstable.
The square-root factor keeps score scale approximately width-independent.

### 4. What is an induction head?

It is a later-layer attention head that implements pattern completion of the
form `[A][B] ... [A] -> [B]`. It attends from the later `A` to the earlier `B`
that followed a matching `A`, then uses its OV path to increase the logit for
`B`. More precisely, the induction circuit includes both that head and an
earlier previous-token head.

### 5. What is K-composition?

K-composition occurs when an earlier head writes a direction into the residual
stream and a later head's key projection reads that direction. In the minimal
induction circuit, a previous-token head writes `A`-related information at the
position containing `B`. The later key at `B` can then advertise "I was
preceded by A," allowing the current `A` query to select it.

### 6. Why does canonical induction require at least two layers?

A first-layer key at position `B` is computed before attention has moved
information from the preceding `A` into that position. It can depend on `B`
and position but not the adjacent token's identity. A first layer can perform
the previous-token write; only a later layer can use the enriched key.

### 7. What is the difference between correlational and causal evidence here?

A high prefix-match attention score correlates a head with the desired source,
but the output might be ignored, canceled, or redundant. Causal evidence
changes the computation and measures the counterfactual behavior. Zeroing all
later induction outputs collapsed accuracy, and zeroing the previous-token
head also collapsed both behavior and the later attention pattern.

### 8. Why is an attention heatmap not automatically an explanation?

Attention weights omit the values, output projection, residual additions, and
downstream processing. A head can attend strongly but move an unimportant
vector. Conversely, a diffuse head can have a large logit effect. Heatmaps are
hypothesis generators that need value-path analysis and intervention.

### 9. Why might ablating a non-induction head still hurt?

The head may be an upstream circuit component, carry positional or separator
information, stabilize a residual direction, or support another redundant
path. Ablation also moves activations off their training distribution. In this
run, layer-0 controls were not induction heads but some materially supported
the broader residual computation.

### 10. Why did individual induction-head ablations have small effects?

All four layer-1 heads learned almost the same prefix-matching function. The
network has redundancy: removing one leaves three copies. The group ablation
is therefore more informative about necessity of the function, while
individual ablations reveal how distributed that function is.

### 11. Did the control-head experiment prove head-level specificity?

Not cleanly. Three induction heads and three layer-0 controls caused similar
accuracy drops, and two individual controls hurt more than any single
induction head. The supported claim is that the second layer and the
previous-token head are necessary. The experiment gives no evidence that the
induction heads matter more than the control heads.

### 12. What was the phase change?

Under the frozen operational definition, the repeated warmup crossed from its
last sub-20% region to 80% in 125 steps, and associative recall did so in 150
steps, with 19.4 and 14.6 point maximum interval jumps. Attention scores rose
at the same time. I call this phase-change-like abrupt learning, not a formal
thermodynamic phase transition.

### 13. Why use a curriculum?

Direct associative training repeatedly converged to an equal-mixture local
optimum because the two heads had to coordinate before either was useful.
Repeated-sequence warmup supplies denser induction supervision. The final
associative stage then removes fixed-offset shortcuts and verifies
content-based retrieval.

### 14. Could the curriculum itself be a confound?

Yes. It changes the training distribution and makes this a synthetic
mechanistic reproduction rather than a direct replica of natural-language
pretraining. That is why final evidence is measured only on the randomized
associative task and why the difference is reported explicitly.

### 15. Why was PyTorch appropriate after a NumPy backprop project?

The learning objective here is mechanistic analysis, not reimplementing
autodiff. PyTorch reduces derivative and broadcasting risk while still
allowing a custom attention implementation, exposed head outputs, and precise
interventions. It lets effort go into experimental validity and causal tests.

### 16. What is the residual stream?

It is the `d_model`-dimensional vector at every position that persists across
blocks. Each head reads selected subspaces and adds an update back. Thinking of
it as a communication channel makes composition concrete: layer 0 writes a
feature, layer 1 reads it through Q, K, or V.

### 17. What do Q-, K-, and V-composition change?

Q-composition changes what a later destination searches for. K-composition
changes how later source positions advertise themselves. Both can change the
attention pattern. V-composition changes the information moved after a source
is selected, so it affects content rather than primarily selection.

### 18. How did you test K-composition in this project?

I combined a weight-space overlap proxy with causal evidence. For `L0H1` to
the four layer-1 heads, K proxies were about 0.35-0.38 while Q/V proxies were
about 0.05-0.12. More decisively, zeroing `L0H1` reduced later prefix matching
from 0.945 to 0.211 and accuracy to the one-layer-like 25% level.

### 19. What would positive unseen-token generalization imply?

If the model retained high accuracy on disjoint token vectors, it would
support a representation-independent equality-and-copy algorithm rather than
memorization of training IDs. It would not prove universal generalization, but
it would be strong evidence that the learned linear maps act generically over
the embedding distribution.

### 20. What does the actual negative OOD result imply?

The previous-token operation transfers, but token matching/copying is partly
specialized to the training embedding subspace. Accuracy of 43.75% is
meaningful transfer above 3.125% chance, yet it fails the 80% criterion and
does not justify saying the model learned a fully token-agnostic algorithm.

### 21. What would it mean to generalize to new tokens but not new lengths?

It would suggest the content operation is generic but positional control is
specialized to the training context geometry. Conversely, length
generalization without token generalization would suggest a reusable
positional algorithm with token-subspace overfitting. Those are separable axes
and should be tested separately.

### 22. How does this connect to in-context learning in large language models?

Induction is a minimal form of learning from the prompt: the model uses a
relationship demonstrated earlier in the current context without changing
weights. Anthropic's 2022 work argued that induction-like circuits may explain
an important portion of in-context learning. This toy result demonstrates the
mechanism, not the stronger claim that all or most frontier-model in-context
learning is induction.

### 23. Why does the one-layer model get 25% instead of 3.125%?

It can recognize which four positions are values and produce a mixture of
their representations. Selecting one of four candidates yields about 25% even
without binding the query key to the correct value. Vocabulary chance is the
wrong baseline once the candidate set is recoverable from syntax.

### 24. How did calibration change the scientific design?

Calibration found two invalid solutions: teacher-forced elimination in a
multi-query task and a two-layer positional alignment circuit that mimicked an
induction stripe. Those failures motivated a single-query task and a final
associative stage. I preserve that history because detecting shortcuts is part
of rigorous experimental work.

### 25. What is the strongest claim you can make?

A tiny two-layer attention-only transformer trained from scratch learned a
previous-token head and second-layer heads that attend to the right source, and
solved synthetic associative recall almost perfectly. Removing the previous-token
head broke both the attention pattern and the accuracy, as the induction circuit
predicts. An otherwise identical one-layer model could not learn the behavior.
Removing three induction heads hurt no more than removing three control heads, and unseen-token generalization was partial, so I
would not claim a complete replica of Anthropic's full methodology or a fully
general algorithm.

### 26. What would you do next?

Run a multi-seed sweep, test context-length OOD separately, compare zero and
mean ablation, measure direct per-head logit contributions, use activation
patching at key versus query positions, and train with a lower-dimensional
shared token manifold to test the embedding-subspace explanation. I would
declare thresholds before that new sweep.

## 18. Files containing the authoritative results

```text
artifacts/metrics/two_layer_history.json
artifacts/metrics/two_layer_phase_change.json
artifacts/metrics/two_layer_heads.json
artifacts/metrics/two_layer_ablation.json
artifacts/metrics/two_layer_ablation.csv
artifacts/metrics/architecture_comparison.json
artifacts/metrics/two_layer_ood.json
```

The prose tables above are derived from those machine-readable files. If code
and prose ever disagree after a new run, the newly generated metrics are the
evidence and this document should be updated.

