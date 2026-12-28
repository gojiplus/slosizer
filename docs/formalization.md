# Formalization

`slosizer` treats reserved-capacity planning as three related problems.

1. **Throughput planning**

   Convert every request into provider-specific capacity work, then ask how many reserved units are needed so burst windows stay inside budget.

2. **Latency planning**

   Split end-to-end latency into baseline model latency plus queue delay induced by bursty arrivals and finite reserved capacity.

3. **Economic planning**

   Maximize expected gross business value after inference and SLO-failure costs, subject to provider purchase constraints and any hard SLO.

## Generic request representation

Each request has:

- arrival time `t`
- total input tokens `I`, including cached tokens
- cached input tokens `C`
- output tokens `O`
- thinking tokens `H`

A provider profile supplies the burndown weights:

- `w_in`
- `w_cache`
- `w_out`
- `w_think`

The request work is:

`B = w_in * (I - C) + w_cache * C + w_out * O + w_think * H`

If a profile has long-context rules, the weights can change once the input-token threshold is crossed.

## Throughput planning

For a window of length `Delta`, the total work in the bucket is:

`D_n(Delta) = sum(B_j for requests in window n)`

If one reserved unit serves `tau` adjusted tokens per second, the required reserved units in that bucket are:

`X_n(Delta) = D_n(Delta) / (tau * Delta)`

That lets us compute:

- mean required units
- p95 / p99 required units
- overload probability `P(X_n > G)`
- expected overflow `E[(X_n - G)+]`
- average spare capacity `E[(G - X_n)+]`

Windows start at zero and are closed on the left and open on the right. We keep every window through the one containing the last request, with the full capacity allowance for that window. The final window may be only partly observed. These are fixed buckets. A burst on either side of a boundary can overload a sliding window even if both fixed buckets fit.

A p95 plan uses the smallest demand value covering at least 95% of windows, separately for each duration. After finding the smallest legal purchase satisfying both the percentile and overload constraints, add headroom and round up to the next legal purchase. The search limit applies before headroom.

## Latency planning

Reserved capacity affects latency through queueing, not through the intrinsic model floor.

`R = L_base + W`

Where:

- `L_base`: model latency with no capacity contention
- `W`: queue delay caused by backlog

The baseline is a nonnegative least-squares fit to uncached input, cached input, output and thinking tokens, plus an intercept. Estimate it on low-load traffic or supply a calibrated model. Fitting to congested requests can absorb some of the queue delay into the baseline. A point prediction also omits residual variation in service time. With maximum output selected, both the workload and the baseline prediction use that output count.

The package uses a simple FCFS fluid queue:

`Q_(n+1) = max(0, Q_n + arrivals_work - service_rate * elapsed_time)`

Queue delay for request `j` is approximated by:

`W_j = backlog_before_j / service_rate`

This is not a perfect service simulator; it is a deliberately pragmatic tail-latency approximation.

### Queue model assumptions

The queue model makes several simplifying assumptions:

1. **Single-server FCFS**: All capacity is treated as a single aggregate server processing requests first-come-first-served. Real deployments may have multiple replicas with their own queues.

2. **Fluid approximation**: Work is treated as continuous rather than discrete tokens. This smooths over per-token generation time variation.

3. **No preemption**: Once a request starts, it runs to completion. The model doesn't account for request cancellation or timeouts.

4. **Deterministic service rate**: The service rate is fixed at `units * throughput_per_unit`. Real systems have variable throughput based on prompt complexity, cache hits, and hardware utilization.

5. **Instantaneous queue joining**: Requests join the queue at their arrival time with no network latency.

These assumptions mean the model tends to underestimate tail latencies when:
- Workload is highly variable (bursty arrivals with long gaps)
- Requests have significantly different sizes
- The system operates near saturation

For safety margins, use `headroom_factor` to add buffer capacity.

## Why percentile choice matters

Optimizing for p95 usually buys fewer reserved units and therefore lower average slack.  
Optimizing for p99 buys more headroom and therefore lower overload probability, but also more idle capacity on average.

That trade-off is not a bug. It is the whole game.

## Economic planning

For the normal fixed-demand case, the trace fixes gross value. A hard SLO removes noncompliant plans, so minimizing inference cost among compliant hybrid plans maximizes profit. `plan_hybrid_capacity()` implements this case without requiring business value.

Let `V_m` be the expected gross business value per hour under model scenario `m`. Let `c_m` be the provisioned price per unit-hour, and let `K_m(G)` be the expected hourly cost of SLO misses at `G` units. The objective is:

`Pi_m(G) = V_m - c_m * G - K_m(G)`

For a hard SLO, the planner restricts the search to capacities where the share of requests at or below the latency threshold is at least the target percentile. In that case `K_m(G) = 0` because noncompliant choices are infeasible. For a priced SLO, `K_m(G)` is the number of bad requests per hour times the stated cost per miss.

`plan_profit_capacity()` evaluates this objective when the user supplies business value. `compare_profit_scenarios()` handles the optional case where models have separate traces or values. The package does not estimate demand changes; each trace is an external workload forecast.

See [Economics and data architecture](economics-and-data.md) for the storage and update contract behind these inputs.
