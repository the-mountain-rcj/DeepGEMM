"""Excel-exported CSV benchmark for MXFP8 x MXFP4 on GB10 (nv_dev).

Calls the existing nv_dev library without changing its kernels or dispatch.
The CSV workflow and first 11 result columns match the B200 runner at ebaec39.
Only D = A @ B.T is tested. --dry-run needs only Python's standard library.
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


RESULT_FIELDS = [
    'testcase_id', 'm', 'k', 'n', 'passed', 'diff', 'max_abs',
    'elapsed_us', 'tflops', 'gbps', 'error', 'gemm_us', 'reduce_us',
]
KERNEL_NAMES = ('sm120_fp8_fp4_gemm_1d1d', 'sm120_split_k_reduce')


def read_cases(path: str) -> list:
    if Path(path).suffix.lower() in ('.xlsx', '.xls', '.xlsm'):
        raise ValueError('Export the Excel sheet as CSV UTF-8 first (testcase_id,m,k,n).')
    cases = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fieldnames = [field.strip() for field in (reader.fieldnames or [])]
        missing = {'testcase_id', 'm', 'k', 'n'}.difference(fieldnames)
        if missing:
            raise ValueError(f'CSV missing columns: {sorted(missing)}')
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError('CSV contains duplicate column names')
        for row in reader:
            if None in row:
                raise ValueError(f'CSV row {reader.line_num}: more values than columns')
            row = {key.strip(): (value or '').strip() for key, value in row.items()}
            if not any(row.values()):
                continue
            try:
                if not row['testcase_id']:
                    raise ValueError('empty testcase_id')
                cases.append({
                    'testcase_id': row['testcase_id'],
                    'm': int(row['m']), 'k': int(row['k']), 'n': int(row['n']),
                })
            except ValueError as exc:
                raise ValueError(f'CSV row {reader.line_num}: {exc}') from exc
    if not cases:
        raise ValueError(f'No cases found in {path}')
    return cases


def validate_case(case: dict, out_dtype: str) -> None:
    if any(case[dim] <= 0 for dim in ('m', 'k', 'n')):
        raise ValueError('M, K and N must be positive integers')
    if case['k'] % 128:
        raise ValueError('K must be a multiple of 128 for K-major mixed FP4 TMA')
    # The runner creates contiguous row-major D. Its TMA row stride is in bytes.
    n_alignment = 8 if out_dtype == 'bf16' else 4
    if case['n'] % n_alignment:
        raise ValueError(f'N must be a multiple of {n_alignment} for {out_dtype} TMA output stride')


def validate_timings(gemm_s: float, reduce_s: float) -> float:
    if not math.isfinite(gemm_s) or gemm_s <= 0:
        raise RuntimeError('No positive GEMM timing found; check CUPTI/Kineto and kernel names')
    if not math.isfinite(reduce_s) or reduce_s < 0:
        raise RuntimeError(f'Invalid split-K reduction timing: {reduce_s}')
    return gemm_s + reduce_s


def load_runtime(target_sm: str, device: int):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA-enabled PyTorch and an NVIDIA GPU are required; use --dry-run for CSV validation')
    torch.cuda.set_device(device)
    capability = torch.cuda.get_device_capability()
    if capability != (int(target_sm[:-1]), int(target_sm[-1])):
        raise RuntimeError(f'Expected SM{target_sm}, got SM{capability[0]}{capability[1]} '
                           f'({torch.cuda.get_device_name()}); choose --target-sm explicitly')
    if int(os.environ.get('DG_USE_NVIDIA_TOOLS', '0')):
        raise RuntimeError('Unset DG_USE_NVIDIA_TOOLS: bench_kineto otherwise returns dummy timings')

    # Use the user's existing library installation and normal Python import path.
    import deep_gemm
    if not hasattr(deep_gemm, 'fp8_fp4_gemm_nt'):
        raise RuntimeError('The imported DeepGEMM has no fp8_fp4_gemm_nt; use an nv_dev installation supporting GB10')
    from deep_gemm.testing import bench_kineto, calc_diff, count_bytes
    from generators import KernelType, MajorTypeAB, QuantConfig, generate_normal

    return SimpleNamespace(
        torch=torch, deep_gemm=deep_gemm, bench_kineto=bench_kineto,
        calc_diff=calc_diff, count_bytes=count_bytes, generate_normal=generate_normal,
        KernelType=KernelType, MajorTypeAB=MajorTypeAB, QuantConfig=QuantConfig,
    )


def run_case(case: dict, args, runtime) -> dict:
    result = dict.fromkeys(RESULT_FIELDS, '')
    result.update(case, passed=False)
    try:
        validate_case(case, args.out_dtype)
        m, k, n = case['m'], case['k'], case['n']
        torch = runtime.torch
        out_dtype = torch.bfloat16 if args.out_dtype == 'bf16' else torch.float
        quant_config = runtime.QuantConfig((32, 32, False, True))
        recipe, recipe_a, recipe_b = quant_config.get_recipes(is_wgrad=False)
        a, b, _, d, ref_d = runtime.generate_normal(
            m, n, k, runtime.MajorTypeAB.KMajor, runtime.MajorTypeAB.KMajor,
            False, out_dtype, runtime.KernelType.Kernel1D1D,
            use_ue8m0=True, quant_config=quant_config,
        )

        def test_func():
            runtime.deep_gemm.fp8_fp4_gemm_nt(
                a, b, d, c=None, disable_ue8m0_cast=False,
                recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b,
            )

        test_func()
        diff = float(runtime.calc_diff(d, ref_d))
        max_abs = float((d.float() - ref_d.float()).abs().amax().item())
        result.update(diff=f'{diff:.8f}', max_abs=f'{max_abs:.8f}')
        if not math.isfinite(diff) or not math.isfinite(max_abs) or diff >= args.max_diff:
            raise AssertionError(f'Invalid or excessive diff: {diff:.8f}, max_abs={max_abs}, limit={args.max_diff}')

        for _ in range(args.warmup):
            test_func()
        torch.cuda.synchronize()
        # A single SM12x GEMM call can launch both GEMM and split-K reduction.
        # bench_kineto averages each match, so use separate names and SUM them.
        # with_multiple_kernels=True with one shared name would average kernels.
        kernel_names = KERNEL_NAMES if args.target_sm != '100' else ('sm100_fp8_fp4_gemm_1d1d', 'sm120_split_k_reduce')
        gemm_s, reduce_s = runtime.bench_kineto(
            test_func, kernel_names, num_tests=args.num_tests,
            suppress_kineto_output=True, flush_l2=not args.no_flush_l2,
        )
        t = validate_timings(gemm_s, reduce_s)
        bytes_count = runtime.count_bytes(a, b, d)
        result.update(
            passed=True, elapsed_us=f'{t * 1e6:.3f}',
            tflops=f'{2 * m * n * k / t / 1e12:.3f}',
            gbps=f'{bytes_count / 1e9 / t:.3f}',
            gemm_us=f'{gemm_s * 1e6:.3f}', reduce_us=f'{reduce_s * 1e6:.3f}',
        )
    except Exception as exc:
        result['error'] = repr(exc)
    return result


def write_results(path: str, results: list) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(results)


def git_revision(root: Path) -> str:
    try:
        return subprocess.check_output(
            ['git', '-C', str(root), 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return 'unavailable'


def write_metadata(args, runtime) -> None:
    torch = runtime.torch
    props = torch.cuda.get_device_properties(args.device)
    metadata = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_revision': git_revision(Path(__file__).resolve().parents[1]),
        'operation': 'D = A @ B.T; existing library dispatch, no kernel modifications',
        'deep_gemm_path': str(runtime.deep_gemm.__file__),
        'deep_gemm_revision': git_revision(Path(runtime.deep_gemm.__file__).resolve().parent),
        'python': platform.python_version(), 'platform': platform.platform(),
        'torch_version': str(torch.__version__), 'torch_cuda_version': torch.version.cuda,
        'gpu': props.name, 'compute_capability': [props.major, props.minor],
        'sm_count': props.multi_processor_count, 'total_memory_bytes': props.total_memory,
        'arguments': vars(args), 'quant_config': [32, 32, False, True],
        'recipe_a': [1, 32], 'recipe_b': [1, 32],
        'timing': 'Kineto mean GEMM + mean split-K reduction; quantization, scale-layout transforms and CPU overhead excluded',
        'cache_state': 'hot' if args.no_flush_l2 else 'upstream bench_kineto 8 GB flush before each call',
        'gbps': 'logical input/output bytes including input scales; not measured DRAM bandwidth or split-K workspace traffic',
        'correctness': 'calc_diff vs original BF16 inputs with FP32 reference matmul, including quantization error',
        'env': {key: value for key, value in os.environ.items()
                if key.startswith('DG_') or key in ('CUDA_VISIBLE_DEVICES', 'CUDA_HOME')},
    }
    metadata_path = Path(args.result_csv).with_suffix('.metadata.json')
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open('w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(f' > metadata: {metadata_path}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run MXFP8 x MXFP4 CSV GEMMs on GB10/SM121 (DeepGEMM nv_dev).')
    parser.add_argument('--csv', required=True, help='Excel-exported UTF-8 CSV with testcase_id,m,k,n columns')
    parser.add_argument('--result-csv', default='result.csv')
    parser.add_argument('--out-dtype', choices=('bf16', 'fp32'), default='bf16')
    parser.add_argument('--max-diff', type=float, default=0.01)
    parser.add_argument('--target-sm', choices=('121', '120', '100'), default='121')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--num-tests', type=int, default=30)
    parser.add_argument('--no-flush-l2', action='store_true', help='Use hot-cache timing; default matches the B200 cold-L2 test')
    parser.add_argument('--dry-run', action='store_true', help='Validate CSV and shapes without importing torch/CUDA; no performance results written')
    args = parser.parse_args(argv)
    if args.num_tests <= 0 or args.warmup < 0 or not math.isfinite(args.max_diff) or args.max_diff <= 0:
        parser.error('Require num-tests > 0, warmup >= 0, and a finite max-diff > 0')
    if Path(args.csv).resolve() in (Path(args.result_csv).resolve(), Path(args.result_csv).with_suffix('.metadata.json').resolve()):
        parser.error('Input CSV must not be overwritten by results or metadata')
    try:
        cases = read_cases(args.csv)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))

    if args.dry_run:
        failures = 0
        for case in cases:
            try:
                validate_case(case, args.out_dtype)
                status = 'VALID'
            except ValueError as exc:
                status = f'INVALID: {exc}'
                failures += 1
            print(f" > id={case['testcase_id']}, m={case['m']}, k={case['k']}, n={case['n']}: {status}")
        print(f' > dry-run: {len(cases) - failures}/{len(cases)} valid; no GPU test performed')
        return int(failures > 0)

    try:
        runtime = load_runtime(args.target_sm, args.device)
    except (ImportError, RuntimeError, ValueError) as exc:
        parser.exit(2, f'Environment error: {exc}\n')
    runtime.torch.manual_seed(args.seed)
    random.seed(args.seed)
    runtime.torch.backends.cuda.matmul.allow_tf32 = False
    print(f' > GPU: {runtime.torch.cuda.get_device_name()} (SM{args.target_sm})')
    print(f' > Library: {runtime.deep_gemm.__file__}')
    print(' > QuantConfig=(32,32,False,True), recipe_a=(1,32), recipe_b=(1,32)')
    print(' > elapsed_us = GEMM + split-K reduction; quantization/scale conversion excluded')
    # Truncate an earlier result at the start, then checkpoint each completed case.
    write_results(args.result_csv, [])
    write_metadata(args, runtime)
    results = []
    for idx, case in enumerate(cases, start=1):
        result = run_case(case, args, runtime)
        results.append(result)
        write_results(args.result_csv, results)
        status = 'PASS' if result['passed'] else 'FAIL'
        print(f" > [{idx}/{len(cases)}] id={case['testcase_id']}, m={case['m']}, k={case['k']}, n={case['n']}: "
              f"{status}, {result['elapsed_us']} us, {result['tflops']} TFLOPS, "
              f"diff={result['diff']}, error={result['error']}", flush=True)
    num_passed = sum(int(row['passed']) for row in results)
    print(f' > result csv: {args.result_csv}')
    print(f' > summary: {num_passed}/{len(results)} passed')
    return int(num_passed != len(results))


if __name__ == '__main__':
    sys.exit(main())
