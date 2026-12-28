"""Fused Metal 4 forward + backward selective-scan kernel for packed BiMamba-1 on Apple Silicon MPS."""

from __future__ import annotations

import functools
import torch

_METAL_SCAN_SRC = r"""
#include <metal_stdlib>
using namespace metal;

constant int MAX_D_STATE = 32;

kernel void selective_scan_fwd(
    device const float* u          [[buffer(0)]],
    device const float* dt         [[buffer(1)]],
    device const float* A          [[buffer(2)]],
    device const float* B          [[buffer(3)]],
    device const float* C          [[buffer(4)]],
    device const float* D_param    [[buffer(5)]],
    device const float* z          [[buffer(6)]],
    device const int*   cu_seqlens [[buffer(7)]],
    device const int*   dims       [[buffer(8)]],  // [D, T, N, K]
    device float*       y          [[buffer(9)]],
    device float*       h_all      [[buffer(10)]],
    uint tid [[thread_position_in_grid]]
) {
    int D = dims[0];
    int T = dims[1];
    int N = dims[2];
    int K = dims[3];
    if ((int)tid >= K * D) return;

    int seg = (int)tid / D;
    int d   = (int)tid % D;
    int s   = cu_seqlens[seg];
    int e   = cu_seqlens[seg + 1];

    float A_reg[MAX_D_STATE];
    float h[MAX_D_STATE];
    for (int n = 0; n < N; ++n) {
        A_reg[n] = A[d * N + n];
        h[n] = 0.0f;
    }
    float D_reg = D_param[d];
    int dT = d * T;

    for (int t = s; t < e; ++t) {
        int idx = dT + t;
        float u_v  = u[idx];
        float dt_v = dt[idx];
        float z_v  = z[idx];

        float acc = D_reg * u_v;
        int h_base = idx * N;
        for (int n = 0; n < N; ++n) {
            float dA = exp(dt_v * A_reg[n]);
            float B_v = B[n * T + t];
            float C_v = C[n * T + t];
            float hn = dA * h[n] + dt_v * B_v * u_v;
            h[n] = hn;
            h_all[h_base + n] = hn;
            acc += hn * C_v;
        }
        float silu_z = z_v / (1.0f + exp(-z_v));
        y[idx] = acc * silu_z;
    }
}

kernel void selective_scan_bwd(
    device const float* grad_y     [[buffer(0)]],
    device const float* u          [[buffer(1)]],
    device const float* dt         [[buffer(2)]],
    device const float* A          [[buffer(3)]],
    device const float* B          [[buffer(4)]],
    device const float* C          [[buffer(5)]],
    device const float* D_param    [[buffer(6)]],
    device const float* z          [[buffer(7)]],
    device const float* h_all      [[buffer(8)]],
    device const int*   cu_seqlens [[buffer(9)]],
    device const int*   dims       [[buffer(10)]], // [D, T, N, K]
    device float*       du         [[buffer(11)]],
    device float*       ddt        [[buffer(12)]],
    device float*       dz         [[buffer(13)]],
    device float*       dA_seg     [[buffer(14)]], // [K, D, N]
    device float*       dD_seg     [[buffer(15)]], // [K, D]
    device atomic<float>* dB       [[buffer(16)]], // [N, T]
    device atomic<float>* dC       [[buffer(17)]], // [N, T]
    uint tid [[thread_position_in_grid]]
) {
    int D = dims[0];
    int T = dims[1];
    int N = dims[2];
    int K = dims[3];
    if ((int)tid >= K * D) return;

    int seg = (int)tid / D;
    int d   = (int)tid % D;
    int s   = cu_seqlens[seg];
    int e   = cu_seqlens[seg + 1];

    float A_reg[MAX_D_STATE];
    float dh[MAX_D_STATE];
    float dA_acc[MAX_D_STATE];
    for (int n = 0; n < N; ++n) {
        A_reg[n] = A[d * N + n];
        dh[n] = 0.0f;
        dA_acc[n] = 0.0f;
    }
    float D_reg = D_param[d];
    float dD_acc = 0.0f;
    int dT = d * T;

    for (int t = e - 1; t >= s; --t) {
        int idx = dT + t;
        float u_v  = u[idx];
        float dt_v = dt[idx];
        float z_v  = z[idx];
        float dy_v = grad_y[idx];

        float sig_z = 1.0f / (1.0f + exp(-z_v));
        float silu_z = z_v * sig_z;
        float dsilu_z = sig_z * (1.0f + z_v * (1.0f - sig_z));

        int h_base = idx * N;
        float y_ssm = D_reg * u_v;
        for (int n = 0; n < N; ++n) {
            y_ssm += h_all[h_base + n] * C[n * T + t];
        }

        dz[idx] = dy_v * y_ssm * dsilu_z;
        float dy_ssm = dy_v * silu_z;
        dD_acc += dy_ssm * u_v;

        float du_v  = dy_ssm * D_reg;
        float ddt_v = 0.0f;
        int prev_base = (idx - 1) * N;

        for (int n = 0; n < N; ++n) {
            float h_t = h_all[h_base + n];
            float h_prev = (t > s) ? h_all[prev_base + n] : 0.0f;
            float B_v = B[n * T + t];
            float C_v = C[n * T + t];

            float dh_t = dh[n] + dy_ssm * C_v;
            float dA_val = exp(dt_v * A_reg[n]);

            atomic_fetch_add_explicit(&dC[n * T + t], dy_ssm * h_t, memory_order_relaxed);
            atomic_fetch_add_explicit(&dB[n * T + t], dh_t * dt_v * u_v, memory_order_relaxed);

            du_v  += dh_t * dt_v * B_v;
            ddt_v += dh_t * (A_reg[n] * dA_val * h_prev + B_v * u_v);
            dA_acc[n] += dh_t * dt_v * dA_val * h_prev;
            dh[n] = dh_t * dA_val;
        }
        du[idx]  = du_v;
        ddt[idx] = ddt_v;
    }

    int seg_d = seg * D + d;
    dD_seg[seg_d] = dD_acc;
    int seg_dn = seg_d * N;
    for (int n = 0; n < N; ++n) {
        dA_seg[seg_dn + n] = dA_acc[n];
    }
}
"""


@functools.lru_cache(maxsize=1)
def _get_metal_lib():
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        return None
    return torch.mps.compile_shader(_METAL_SCAN_SRC)


def metal_scan_available() -> bool:
    return _get_metal_lib() is not None


class _FusedMetalSelectiveScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D_param: torch.Tensor,
        z: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        # u, dt, z: (1, D, T); A: (D, N); B, C: (1, N, T); D_param: (D,)
        orig_dtype = u.dtype
        dev = u.device
        _, D, T = u.shape
        N = A.shape[1]
        assert N <= 32, f"d_state={N} exceeds MAX_D_STATE=32"
        K = int(cu_seqlens.numel()) - 1

        u_f = u.squeeze(0).float().contiguous()
        dt_f = dt.squeeze(0).float().contiguous()
        A_f = A.float().contiguous()
        B_f = B.squeeze(0).float().contiguous()
        C_f = C.squeeze(0).float().contiguous()
        D_f = D_param.float().contiguous()
        z_f = z.squeeze(0).float().contiguous()
        cu_i = cu_seqlens.to(device=dev, dtype=torch.int32).contiguous()
        dims = torch.tensor([D, T, N, K], device=dev, dtype=torch.int32)

        y = torch.empty((D, T), device=dev, dtype=torch.float32)
        h_all = torch.empty((D, T, N), device=dev, dtype=torch.float32)

        lib = _get_metal_lib()
        assert lib is not None
        lib.selective_scan_fwd(u_f, dt_f, A_f, B_f, C_f, D_f, z_f, cu_i, dims, y, h_all, threads=K * D)

        ctx.save_for_backward(u_f, dt_f, A_f, B_f, C_f, D_f, z_f, h_all, cu_i, dims)
        ctx.orig_dtype = orig_dtype
        ctx.D = D
        ctx.T = T
        ctx.N = N
        ctx.K = K
        return y.unsqueeze(0).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        u_f, dt_f, A_f, B_f, C_f, D_f, z_f, h_all, cu_i, dims = ctx.saved_tensors
        D, T, N, K = ctx.D, ctx.T, ctx.N, ctx.K
        dev = u_f.device

        gy_f = grad_y.squeeze(0).float().contiguous()
        du = torch.empty((D, T), device=dev, dtype=torch.float32)
        ddt = torch.empty((D, T), device=dev, dtype=torch.float32)
        dz = torch.empty((D, T), device=dev, dtype=torch.float32)
        dA_seg = torch.empty((K, D, N), device=dev, dtype=torch.float32)
        dD_seg = torch.empty((K, D), device=dev, dtype=torch.float32)
        dB = torch.zeros((N, T), device=dev, dtype=torch.float32)
        dC = torch.zeros((N, T), device=dev, dtype=torch.float32)

        lib = _get_metal_lib()
        assert lib is not None
        lib.selective_scan_bwd(
            gy_f, u_f, dt_f, A_f, B_f, C_f, D_f, z_f, h_all, cu_i, dims,
            du, ddt, dz, dA_seg, dD_seg, dB, dC,
            threads=K * D,
        )

        dA = dA_seg.sum(dim=0)
        dD = dD_seg.sum(dim=0)
        dt_orig = ctx.orig_dtype
        return (
            du.unsqueeze(0).to(dt_orig),
            ddt.unsqueeze(0),
            dA,
            dB.unsqueeze(0).to(dt_orig),
            dC.unsqueeze(0).to(dt_orig),
            dD,
            dz.unsqueeze(0).to(dt_orig),
            None,
        )


def fused_metal_packed_selective_scan(
    u: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    z: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    return _FusedMetalSelectiveScanFn.apply(u, dt, A, B, C, D, z, cu_seqlens)
