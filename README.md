# carp-lbm

Sparse Folded-Brick `D3Q19` Lattice Boltzmann Method (`LBM`) & Conservative `FVM <-> LBM` Multiscale Coupler for Carp Lisp + WebGPU.

## Architecture

- **`lbm_bits.h` & `lbm_solver.carp`**:
  - **`LbmCodec`**: Compact `Q2.14` equilibrium-deviation `D3Q19` distribution encoding (`f_i - w_i`) with `FOLD_BIT` inline compression for quiescent resting-equilibrium `4x4x4` bricks (`0` `RingPool` slots in calm fluid!).
  - **`LbmCoupler`**: Exact moment-conserving `FVM (rho, u, p, S_ij) <-> D3Q19` Chapman–Enskog reconstruction and restriction across coarse FVM core bricks and active LBM free-surface/shockwave leaf bricks.
  - **`SparseLbm64`**: `PyramidBlas64` + `RingPool` BGK / acoustic shockwave solver with partial-slip solid wall bounce-back.
- **`lbm_wgsl.carp`**:
  - Composable Dawn/Tint-strict WebGPU WGSL generators for `4x4x4 = 64`-thread workgroup `D3Q19` collision-streaming and hybrid `FVM <-> LBM` coupling.

## Testing

```bash
CARP_DIR=/path/to/Carp carp -x --log-memory test/lbm_test.carp
```
