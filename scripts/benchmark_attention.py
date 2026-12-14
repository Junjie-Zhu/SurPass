"""CUDA benchmark of SurPass chain-gated attention, including learned-bias gradients.

python -m scripts.benchmark_attention --lengths 256 512 1024 --backward
Compilation/first-call time is separate from steady-state measurements. This
benchmarks attention with supplied biases, not the complete generative model.
"""

import argparse
import json
import time
from contextlib import nullcontext

import torch

from src.model.attention import flex_unavailable_reason
from src.model.layers import ChainGatedAttention


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lengths', type=int, nargs='+', default=[256, 512, 1024])
    parser.add_argument('--backends', nargs='+', choices=['explicit', 'sdpa', 'flex', 'auto'],
                        default=['explicit', 'sdpa', 'flex'])
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--heads', type=int, default=12)
    parser.add_argument('--head-dim', type=int, default=64)
    parser.add_argument('--chains', type=int, default=2)
    parser.add_argument('--registers', type=int, default=10)
    parser.add_argument('--dtype', choices=['float32', 'bfloat16', 'float16'], default='bfloat16')
    parser.add_argument('--backward', action='store_true')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=20)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error('CUDA is required to benchmark the compiled FlexAttention kernel')
    if min(*args.lengths, args.batch_size, args.heads, args.head_dim, args.chains,
           args.iterations) < 1 or min(args.registers, args.warmup) < 0:
        parser.error('Lengths, dimensions, chains and iterations must be positive; registers/warmup nonnegative')
    dtype = getattr(torch, args.dtype)
    rows = []
    torch.manual_seed(42)
    for residues in args.lengths:
        length, dim = residues + args.registers, args.heads * args.head_dim
        model = ChainGatedAttention(dim, args.heads, 'explicit').cuda()
        tokens = torch.randn(args.batch_size, length, dim, device='cuda', dtype=dtype).requires_grad_(args.backward)
        bias = torch.randn(args.batch_size, args.heads, length, length, device='cuda').requires_grad_(args.backward)
        mask = torch.ones(args.batch_size, length, dtype=torch.bool, device='cuda')
        chain = torch.arange(residues, device='cuda') * args.chains // residues
        cross = torch.zeros(args.batch_size, length, length, dtype=torch.bool, device='cuda')
        cross[:, args.registers:, args.registers:] = chain[:, None] != chain[None, :]
        projection = torch.randn(args.batch_size, length, dim, device='cuda')

        def clear():
            model.zero_grad(set_to_none=True)
            tokens.grad = bias.grad = None

        def step():
            clear()
            with nullcontext() if args.backward else torch.no_grad():
                with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                    output = model(tokens, bias, mask, cross)
                    loss = (output.float() * projection).mean()
                if args.backward:
                    loss.backward()
            return output.detach()

        # Untimed, explicit reference for numerical correctness with identical inputs/weights.
        expected = step().cpu()
        expected_bias_grad = bias.grad.detach().cpu() if args.backward else None
        for backend in args.backends:
            probe = torch.empty(1, args.heads, 1, args.head_dim, device='cuda', dtype=dtype)
            reason = flex_unavailable_reason(probe) if backend == 'flex' else None
            if reason:
                rows.append(dict(residues=residues, backend=backend, skipped=reason))
                continue
            model.attention_backend = backend
            torch.cuda.synchronize()
            start = time.perf_counter()
            actual = step()
            torch.cuda.synchronize()
            first_ms = (time.perf_counter() - start) * 1000
            tolerance = .03 if dtype != torch.float32 else 5e-4
            torch.testing.assert_close(actual.cpu(), expected, atol=tolerance, rtol=tolerance)
            output_error = (actual.cpu().float() - expected.float()).abs().max().item()
            grad_error = None
            if args.backward:
                actual_grad = bias.grad.detach().cpu()
                torch.testing.assert_close(actual_grad, expected_bias_grad, atol=tolerance, rtol=tolerance)
                grad_error = (actual_grad - expected_bias_grad).abs().max().item()
            del actual
            for _ in range(args.warmup):
                step()
            clear()
            torch.cuda.synchronize()
            base_memory = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(args.iterations):
                step()
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000 / args.iterations
            rows.append(dict(residues=residues, tokens=length, backend=backend,
                             first_call_ms=first_ms, step_ms=elapsed_ms,
                             peak_extra_mib=(torch.cuda.max_memory_allocated() - base_memory) / 2**20,
                             max_abs_output_error=output_error, max_abs_bias_grad_error=grad_error))
    print(json.dumps(dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), dtype=args.dtype,
                          backward=args.backward, batch_size=args.batch_size, results=rows), indent=2))


if __name__ == '__main__':
    main()
