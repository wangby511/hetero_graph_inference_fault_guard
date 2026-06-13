# Limitations

## Synthetic data

The prototype uses synthetic recommender inference graphs. The generated workload is designed to resemble common operator patterns, but it is not a trace from a production recommender system.

## Abstract hardware model

Device throughput, memory, energy, bandwidth, and failure probability are abstract parameters. They support controlled algorithm comparison but should not be interpreted as physical measurements.

## Simplified runtime behavior

The latency model assumes deterministic topological execution with transfer delays. It does not model kernel launch overhead, caching, batching, queuing, compilation effects, or runtime contention.

## Lightweight optimization

The improved scheduler uses local search rather than an exact optimizer. This makes the prototype easy to run on a laptop, but it does not guarantee a globally optimal placement.

## No production integration

The project does not integrate with PyTorch, TensorFlow, Triton, CUDA, cloud schedulers, or hardware telemetry systems. Such integration would be a natural next step.

## Future work

Future extensions could include:

- real model execution traces
- measured accelerator profiles
- dynamic online rescheduling
- multi-batch inference simulation
- uncertainty-aware failure modeling
- comparison with integer programming or graph neural scheduling methods
- deployment hooks for runtime systems and compiler stacks
