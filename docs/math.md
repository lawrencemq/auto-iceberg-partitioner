# The math

Notation: a workload is a set of scans $q$, each with weight $w_q$ (runs per window). The
table holds $|T|$ bytes in files $f$. A layout is $L = (\text{partition spec}, \text{sort})$.

**Benefit unit: full-table scans saved.** For one scan under layout $L$:

$$
\text{saved}(q, L) \;=\; \text{ColProj}(q)\,\Big(1 - \frac{\sum_{f \in F_q(L)} \text{bytes}(f)}{|T|}\Big)
\;-\; |F_q(L)|\,\frac{c_{\text{open}}\, S_{\text{file}}}{|T|}
$$

- $F_q(L)$ is the set of files that survive pruning.
- $\text{ColProj}(q)$ is the fraction of the table's bytes in the columns $q$ reads.
- The last term charges each opened file $c_{\text{open}}$ (default 0.02) of a full file's
  bytes $S_{\text{file}}$. This is what makes thousands of tiny partitions a loss even when
  they prune well.

The workload benefit is $B(L) = \sum_q w_q\,\text{saved}(q, L)$. Replay computes it exactly
for the current layout (real manifests) and for each candidate (shadow files).

**Heuristic estimate** (paper Eq. 2, with exponential backoff):

$$
\hat B(L) \;=\; \sum_q w_q\, \mathbb{1}[q \text{ filters a key of } L]\,\big(1-\sigma_q(L)\big)\,\text{ColProj}(q),
\qquad
\sigma_q(L) = \max\Big(\prod_{k=1}^{K} \sigma_{(k)}^{1/k},\; \tfrac{1}{N_{\text{files}}}\Big)
$$

- $\sigma_{(1)} \le \sigma_{(2)} \le \dots$ are the per-key selectivities of $q$, most
  selective first. The $1/k$ exponent discounts later keys, which cluster less well.
- Each selectivity is floored by the layout's granularity: $1/\#\text{partitions}$ for a
  partition field, and $N_{\text{files}}^{-1/K}$ for each column of a $K$-column z-order.
- A linear sort stops counting keys after the first range predicate.

**Feedback correction** (Eq. 4, 6). After verification, store
$\delta_L = \text{clip}\big((B_{\text{verified}} - \hat B)/|Q|,\,-1,\,1\big)$. Later estimates
for $L$ use $\hat B'(L) = \hat B(L) + \delta_L\,|Q|$.

**Hysteresis** (Eq. 5). A candidate must clear

$$
B_{\text{new}} \;\ge\; \max\Big(B_{\text{cur}} + \alpha^{n} - 1,\;\; \theta' B_{\text{cur}}\Big),
\qquad \theta' = 1 + (\theta - 1)\min\!\Big(1, \tfrac{B_{\text{cur}}}{B_{\max}}\Big)
$$

- $n$ counts past layout changes, read from the table's spec and sort-order history, so each
  change makes the next one harder. Defaults: $\alpha = 2$, $\theta = 1.1$.
- $\theta'$ relaxes the relative margin when the current layout is far from the best known.

**Cost** (Eq. 1). Let $W$ be the bytes written in the window. Maintaining layout $L$ on new
data costs $c_L\,W/|T|$ scan-equivalents per window. The paper uses one constant, $c = 20$, for
clustering. Here $c_L$ depends on the kind of layout, because Iceberg maintains the kinds very
differently:

| kind | what maintenance does | $c_L$ (default) |
|---|---|---:|
| partition | writers route rows to partitions; compaction bin-packs within one | $c_p = 2$ |
| linear sort | compaction sorts every rewritten file group | $c_s = 10$ |
| z-order | compaction computes interleaved keys, then sorts | $c_z = 20$ |

Costs add: `partition + sort` costs $c_p + c_s$. Rewriting existing data costs
$r\,\max(c_L, 1)$, with $r = 2$ for a read plus a write. The recommendation is CHANGE only if
the net incremental gain is positive:

$$
\Delta_L = B(L) - B_{\text{cur}} - c_L\,\frac{W}{|T|} \;>\; 0
$$

Existing data is rewritten only if the benefit gap amortizes the rewrite:
$\Delta_L \cdot \text{windows} > r\,c_L$.

**Partition first.** Let $L^*$ be the verified layout with the largest net gain $\Delta$.
Kinds are ranked by maintenance cost: none < partition < partition + sort < sort < z-order.
The advisor picks the *cheapest-ranked* verified layout $L$ with

$$
\Delta_L > 0 \quad\text{and}\quad (1 + m)\,\Delta_L \;\ge\; \Delta_{L^*},
$$

where $m$ is `layout_preference_margin` (default 0.10). A sort or z-order must therefore beat
partitioning alone by more than 10% of net gain. The best partition-only candidate is always
verified, so this comparison is measured, not guessed. When the chosen layout adds a sort, the
explanation shows a staged rollout: the partition spec alone, then with the sort.

**Write intensity** (Eq. 7):

$$
I = \frac{W/|T|}{N_{\text{scans}}}
$$

Each kind has its own gate, $I > 1/c_L$. With the defaults, a write intensity between 0.1
and 0.5 rules out sorts and z-order ($1/c_s = 0.1$) but still allows partitioning
($1/c_p = 0.5$). Above every gate the advisor keeps the current layout, or recommends
dropping an existing sort order (REMOVE_CLUSTERING).

**File-size guardrails.** A partition spec is sized before it is proposed. Given per-partition
bytes $b_p$ (estimated from the sample, or uniformly from distinct counts), Iceberg's
compaction writes

$$
n_p = \Big\lfloor \frac{b_p}{t} \Big\rfloor + \mathbb{1}\Big[b_p \bmod t > 0.75\,t\Big]
\quad(\text{at least } 1)
$$

files of balanced size $b_p / n_p$ in each partition. This is `SizeBasedFileRewriter`'s rule.
The target $t$ is the table's `write.target-file-size-bytes`, clamped to
$[\,128\,\text{MiB}/0.75,\; 512\,\text{MiB}\,]$ so balanced files land at or above the
minimum. A spec is accepted only if

- at least 85% of bytes land in files of at least 128 MiB (`min_healthy_bytes_share`), and
- at most 50% of files are smaller than that (`max_small_file_share`).

That tolerates a tail of small partitions, such as the current day, but not a spec that
shreds the table. Rejected grains fall back: temporal transforms coarsen (`hour` → `day` →
`month` → `year`), identity on a high-cardinality column becomes `bucket` or `truncate`, and
bucket counts shrink until files are healthy. A table smaller than two minimum-size files is
not partitioned at all. Each rejection is listed in `rec.rejected_partitions` and in the
explanation.

**Sampling bias correction (an addition to the paper).** A shadow file holds $m$ sampled rows
standing for $n = m/\text{fraction}$ real rows. Extremes of $m$ draws are less extreme than
extremes of $n$, so tail predicates such as `amount >= 500` look more selective than they
are. The effect is strongest with small partitions.

The correction works in rank space, using only the uniformly sampled rows. Let $[a, b]$ be a
file's sampled rank range, with support estimate $[a - g,\, b + g]$ where $g = (b-a)/(m-1)$.
The bounds are widened to the expected extremes of $n$ draws:

$$
\text{lo} = s_{\text{lo}} + \frac{s_{\text{hi}}-s_{\text{lo}}}{n+1},
\qquad
\text{hi} = s_{\text{lo}} + \frac{(s_{\text{hi}}-s_{\text{lo}})\,n}{n+1}
$$

Here $s_{\text{lo}} = a - g$ and $s_{\text{hi}} = b + g$. Properties:

- At $n = m$ this is the identity.
- Columns the layout determines are tied within a file ($a = b$), so they are left alone.
- Partition source columns are never widened.

**Accuracy metric.** The verifier is scored as in the paper's Figure 9. The metric is $R^2$
between predicted and observed per-scan bytes fractions across all (scan, layout) pairs. The
observed values come from pyiceberg's planner on the physically written layout.
