# Viability: TPC-H SF1

110 queries (5 variants of each TPC-H query); sample fraction 10%; ~400 files per table; top-K 6.

## lineitem

- rows 6,001,215; files 446; write 2.2s; advise 4.1s (sample 10% of rows, 45 files)
- scans 105 (weight 30.0 each); action **change** -> `partition by [l_shipmode] sort by [zorder(l_shipdate, l_receiptdate)]`
- bytes skipped, measured on physically written tables: unclustered 0.0%, expert `partition by [-] sort by [l_shipdate]` 29.1%, **recommended 33.3%**
- verifier accuracy R^2 over 735 (scan, layout) points: **1.0000** (paper: 0.998)
- rank correlation heuristic vs. actual among verified candidates: -0.11 (why verification matters)

| layout | heuristic | verified | predicted skipped | actual skipped | R^2 |
|---|---:|---:|---:|---:|---:|
| `partition by [l_shipmode] sort by [zorder(l_shipdate, l_receiptdate)]` **(chosen)** | 291.2 | 261.2 | 33.3% | 33.3% | 1.000 |
| `partition by [month(l_shipdate)] sort by [l_shipmode, l_receiptdate]` | 292.4 | 257.0 | 33.1% | 33.1% | 1.000 |
| `partition by [year(l_receiptdate)] sort by [zorder(l_shipdate, l_shipmode)]` | 291.2 | 257.9 | 33.0% | 32.9% | 1.000 |
| `partition by [month(l_receiptdate)] sort by [zorder(l_shipdate, l_shipmode)]` | 291.2 | 253.3 | 32.8% | 32.7% | 1.000 |
| `partition by [month(l_shipdate)] sort by [zorder(l_shipmode, l_quantity, l_receiptdate)]` | 295.9 | 246.1 | 32.1% | 32.1% | 1.000 |
| `partition by [month(l_shipdate)] sort by [zorder(l_shipmode, l_shipinstruct, l_receiptdate)]` | 296.2 | 244.8 | 31.9% | 31.9% | 1.000 |
| `partition by [-] sort by [l_shipdate]` | 217.5 | 214.6 | 29.1% | 29.1% | 1.000 |

## orders

- rows 1,500,000; files 450; write 1.2s; advise 0.6s (sample 10% of rows, 45 files)
- scans 60 (weight 30.0 each); action **change** -> `partition by [-] sort by [o_orderdate]`
- bytes skipped, measured on physically written tables: unclustered 0.0%, expert `partition by [-] sort by [o_orderdate]` 37.0%, **recommended 37.0%**
- verifier accuracy R^2 over 420 (scan, layout) points: **1.0000** (paper: 0.998)
- rank correlation heuristic vs. actual among verified candidates: 0.32 (why verification matters)

| layout | heuristic | verified | predicted skipped | actual skipped | R^2 |
|---|---:|---:|---:|---:|---:|
| `partition by [o_orderstatus] sort by [o_orderdate]` | 146.9 | 123.8 | 37.3% | 37.3% | 1.000 |
| `partition by [month(o_orderdate)] sort by [zorder(o_orderdate, o_orderstatus)]` | 146.9 | 122.6 | 37.3% | 37.2% | 1.000 |
| `partition by [year(o_orderdate)] sort by [zorder(o_orderdate, o_orderstatus)]` | 141.1 | 123.7 | 37.3% | 37.2% | 1.000 |
| `partition by [-] sort by [zorder(o_orderdate, o_orderstatus)]` | 146.4 | 123.7 | 37.2% | 37.2% | 1.000 |
| `partition by [-] sort by [o_orderdate]` **(chosen)** | 141.1 | 123.5 | 37.0% | 37.0% | 1.000 |
| `partition by [month(o_orderdate)] sort by [o_orderstatus]` | 146.9 | 121.2 | 37.0% | 36.9% | 1.000 |
| `partition by [year(o_orderdate)] sort by [o_orderstatus]` | 141.1 | 103.5 | 32.7% | 32.6% | 1.000 |

