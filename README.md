# MorphoPhysics

MorphoPhysics is an experimental physics-simulation project for deformable and articulated structures used in 3D characters and related applications.

The project investigates how physically plausible motion and deformation can be achieved under real-time computational constraints, without tying the simulation to a particular character rig, asset format, renderer, or application framework.

## Goals

- Prioritize real-time performance while retaining controllable physical fidelity.
- Reuse general physical models across different structures instead of building isolated solvers for every use case.
- Keep assumptions about topology, scale, attachment, and boundary conditions explicit and as limited as practical.
- Validate numerical behavior in Python before implementing performance-critical components in C++.
- Evaluate stability, constraint error, observable motion, and computational cost rather than relying on visual plausibility alone.

## Areas of investigation

The intended scope includes flexible filaments such as hair, fur, and tails; cloth and thin deformable surfaces; articulated rigid structures; volumetric soft bodies; and contact, collision, and friction between these components. These are research directions, not claims of currently supported features.

## Development approach

Python experiments are the first stage. Each experiment should isolate a physical question, expose its assumptions and parameters, and produce reproducible results. C++ implementation will follow when a model and its numerical behavior are sufficiently understood.

The initial experiment focuses on a flexible strand. It provides a small test bed for attachment constraints, stretch and bend behavior, time integration, and stability. The experiment is deliberately independent of a renderer or a specific character representation.

## Repository layout

- `experiments/`: numerical experiments and scripts.
- `tests/`: automated checks for numerical behavior.
- `cpp/`: future C++ implementation.

The layout will evolve as the validated models and implementation boundaries become clearer.

## Project plan

The broader physical scope, material model, contact strategy, and development phases are documented in [PROJECT.md](PROJECT.md).

## Status

This project is at an experimental stage. Interfaces, numerical methods, and directory structure may change. No production-ready solver or stable API is currently promised.

## License

Released under the MIT License. See [LICENSE](LICENSE).
