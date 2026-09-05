"""CPU-only regression tests for the Excel/CSV benchmark harness.

Run with ``python tests/test_mxfp8_mxfp4_custom_cpu.py``. Tensor operations are
mocked only to verify harness dispatch and accounting; these tests do not
validate CUDA kernels or make claims about measured GPU performance.
"""

import builtins
import contextlib
import csv
import importlib.util
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock


_SPEC = importlib.util.spec_from_file_location(
    'mxfp8_mxfp4_custom_runner',
    Path(__file__).with_name('test_mxfp8_mxfp4_custom.py'),
)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


def make_args(**overrides):
    values = dict(out_dtype='bf16', max_diff=0.01,
                  warmup=2, num_tests=7, target_sm='121', no_flush_l2=False)
    values.update(overrides)
    return SimpleNamespace(**values)


def make_runtime(timing=(2e-6, 3e-6), diff=0.002, max_abs=0.25):
    d = mock.MagicMock(name='D')
    ref_d = mock.MagicMock(name='reference_D')
    d.float.return_value.__sub__.return_value.abs.return_value.amax.return_value.item.return_value = max_abs
    c = None
    a, b = object(), object()
    config = mock.Mock(name='quant_config')
    config.get_recipes.return_value = (None, (1, 32), (1, 32))
    runtime = SimpleNamespace(
        torch=SimpleNamespace(bfloat16=object(), float=object(),
                              cuda=SimpleNamespace(synchronize=mock.Mock())),
        deep_gemm=SimpleNamespace(fp8_fp4_gemm_nt=mock.Mock()),
        bench_kineto=mock.Mock(return_value=timing),
        calc_diff=mock.Mock(return_value=diff),
        count_bytes=mock.Mock(return_value=96),
        generate_normal=mock.Mock(return_value=(a, b, c, d, ref_d)),
        QuantConfig=mock.Mock(return_value=config),
        MajorTypeAB=SimpleNamespace(KMajor=object()),
        KernelType=SimpleNamespace(Kernel1D1D=object()),
    )
    return runtime, (a, b, c, d, ref_d)


class CSVTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def csv_file(self, text, name='cases.csv'):
        path = self.root / name
        path.write_text(text, encoding='utf-8-sig')
        return path

    def test_bom_header_whitespace_chinese_ids_and_mkn_order(self):
        path = self.csv_file(' testcase_id , m , k , n , note\n'
                             ' 解码测试 , 1 , 128 , 8 , extra\n'
                             ',,,,\n'
                             'prefill,32,256,16,\n')
        self.assertEqual(runner.read_cases(str(path)), [
            dict(testcase_id='解码测试', m=1, k=128, n=8),
            dict(testcase_id='prefill', m=32, k=256, n=16),
        ])

    def test_missing_duplicate_and_empty_columns(self):
        cases = [
            ('testcase_id,m,k\nx,1,128\n', 'missing columns'),
            ('testcase_id,m,k,n, m\nx,1,128,8,1\n', 'duplicate'),
            ('', 'missing columns'),
            ('testcase_id,m,k,n\n', 'No cases'),
        ]
        for text, message in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    runner.read_cases(str(self.csv_file(text)))

    def test_malformed_rows_report_line(self):
        for row in ('x,1,128,8,extra', 'x,1,128', ',1,128,8', 'x,1.5,128,8'):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, 'CSV row 2'):
                    runner.read_cases(str(self.csv_file('testcase_id,m,k,n\n' + row + '\n')))

    def test_excel_file_is_rejected_before_opening(self):
        for suffix in ('.xlsx', '.XLS', '.xlsm'):
            with self.subTest(suffix=suffix):
                with self.assertRaisesRegex(ValueError, 'Export the Excel sheet'):
                    runner.read_cases(str(self.root / ('input' + suffix)))

    def test_result_schema_bom_and_chinese_id_roundtrip(self):
        result = dict.fromkeys(runner.RESULT_FIELDS, '')
        result.update(testcase_id='矩阵甲', m=1, k=128, n=8, passed=True)
        output = self.root / 'nested' / 'result.csv'
        runner.write_results(str(output), [result])
        self.assertTrue(output.read_bytes().startswith(b'\xef\xbb\xbf'))
        with output.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames[:11], [
                'testcase_id', 'm', 'k', 'n', 'passed', 'diff', 'max_abs',
                'elapsed_us', 'tflops', 'gbps', 'error',
            ])
            self.assertEqual(next(reader)['testcase_id'], '矩阵甲')

    def invoke_dry_run(self, path, *extra):
        output = self.root / 'uncreated' / 'result.csv'
        original_import = builtins.__import__

        def no_gpu_import(name, *args, **kwargs):
            if name.split('.')[0] in ('torch', 'deep_gemm', 'generators'):
                raise AssertionError(f'Dry-run imported GPU dependency: {name}')
            return original_import(name, *args, **kwargs)

        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch('builtins.__import__', side_effect=no_gpu_import), \
                mock.patch.object(runner, 'load_runtime', side_effect=AssertionError('runtime loaded')), \
                mock.patch.object(runner, 'write_results') as write_results, \
                mock.patch.object(runner, 'write_metadata') as write_metadata, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = runner.main(['--csv', str(path), '--result-csv', str(output), '--dry-run', *extra])
            except SystemExit as exc:
                code = exc.code
            write_results.assert_not_called()
            write_metadata.assert_not_called()
        self.assertFalse(output.parent.exists())
        return code, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_is_cpu_only_and_preserves_input(self):
        path = self.csv_file('testcase_id,m,k,n\n甲,1,128,8\n')
        before = path.read_bytes()
        code, stdout, _ = self.invoke_dry_run(path)
        self.assertEqual(code, 0)
        self.assertIn('1/1 valid', stdout)
        self.assertEqual(path.read_bytes(), before)

    def test_dry_run_invalid_shape_returns_one_and_lists_all_rows(self):
        path = self.csv_file('testcase_id,m,k,n\nbad,1,32,8\ngood,1,128,8\n')
        code, stdout, _ = self.invoke_dry_run(path)
        self.assertEqual(code, 1)
        self.assertIn('INVALID', stdout)
        self.assertIn('id=good', stdout)
        self.assertIn('1/2 valid', stdout)

    def test_parse_errors_exit_two(self):
        path = self.csv_file('testcase_id,m,k,n\nx,1,128,8\n')
        for extra in (('--num-tests', '0'), ('--warmup', '-1'),
                      ('--max-diff', 'nan'), ('--max-diff', 'inf'),
                      ('--max-diff', '0'), ('--out-dtype', 'fp16')):
            with self.subTest(extra=extra):
                code, _, stderr = self.invoke_dry_run(path, *extra)
                self.assertEqual(code, 2)
                self.assertIn('error:', stderr)
        malformed = self.csv_file('m,k,n\n1,128,8\n', 'malformed.csv')
        self.assertEqual(self.invoke_dry_run(malformed)[0], 2)

    def test_accumulate_option_is_rejected(self):
        path = self.csv_file('testcase_id,m,k,n\nx,1,128,8\n')
        code, _, stderr = self.invoke_dry_run(path, '--accumulate')
        self.assertEqual(code, 2)
        self.assertIn('unrecognized arguments: --accumulate', stderr)


class RuntimeImportTests(unittest.TestCase):
    def fake_modules(self, capability=(12, 1)):
        torch = ModuleType('torch')
        torch.cuda = SimpleNamespace(
            is_available=mock.Mock(return_value=True),
            set_device=mock.Mock(),
            get_device_capability=mock.Mock(return_value=capability),
            get_device_name=mock.Mock(return_value='NVIDIA GB10'),
        )
        deep_gemm = ModuleType('deep_gemm')
        deep_gemm.__file__ = '/opt/venv/lib/python3.12/site-packages/deep_gemm/__init__.py'
        deep_gemm.fp8_fp4_gemm_nt = mock.Mock()
        testing = ModuleType('deep_gemm.testing')
        for name in ('bench_kineto', 'calc_diff', 'count_bytes'):
            setattr(testing, name, mock.Mock())
        generators = ModuleType('generators')
        for name in ('KernelType', 'MajorTypeAB', 'QuantConfig', 'generate_normal'):
            setattr(generators, name, mock.Mock())
        return {'torch': torch, 'deep_gemm': deep_gemm,
                'deep_gemm.testing': testing, 'generators': generators}

    def test_uses_installed_deep_gemm_without_modifying_import_path(self):
        modules = self.fake_modules()
        import_path = list(sys.path)
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.dict(runner.os.environ, {'DG_USE_NVIDIA_TOOLS': '0'}):
            runtime = runner.load_runtime('121', 2)
        self.assertEqual(sys.path, import_path)
        self.assertIs(runtime.deep_gemm, modules['deep_gemm'])
        self.assertIs(runtime.bench_kineto, modules['deep_gemm.testing'].bench_kineto)
        self.assertIs(runtime.generate_normal, modules['generators'].generate_normal)
        modules['torch'].cuda.set_device.assert_called_once_with(2)

    def test_wrong_gpu_is_rejected(self):
        modules = self.fake_modules(capability=(10, 0))
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.dict(runner.os.environ, {'DG_USE_NVIDIA_TOOLS': '0'}), \
                self.assertRaisesRegex(RuntimeError, 'Expected SM121, got SM100'):
            runner.load_runtime('121', 0)

    def test_profiler_dummy_timings_are_rejected(self):
        modules = self.fake_modules()
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.dict(runner.os.environ, {'DG_USE_NVIDIA_TOOLS': '1'}), \
                self.assertRaisesRegex(RuntimeError, 'dummy timings'):
            runner.load_runtime('121', 0)


class ShapeAndTimingTests(unittest.TestCase):
    def test_small_m_and_dtype_specific_stride(self):
        runner.validate_case(dict(m=1, k=128, n=8), 'bf16')
        runner.validate_case(dict(m=3, k=256, n=4), 'fp32')
        with self.assertRaisesRegex(ValueError, 'multiple of 8'):
            runner.validate_case(dict(m=3, k=128, n=4), 'bf16')
        with self.assertRaisesRegex(ValueError, 'multiple of 4'):
            runner.validate_case(dict(m=3, k=128, n=6), 'fp32')

    def test_positive_dimensions_and_k_alignment(self):
        for dimension in ('m', 'k', 'n'):
            for value in (0, -1):
                case = dict(m=1, k=128, n=8)
                case[dimension] = value
                with self.subTest(dimension=dimension, value=value), self.assertRaises(ValueError):
                    runner.validate_case(case, 'bf16')
        with self.assertRaisesRegex(ValueError, 'multiple of 128'):
            runner.validate_case(dict(m=1, k=32, n=8), 'bf16')

    def test_split_k_timing_is_sum_not_average(self):
        self.assertAlmostEqual(runner.validate_timings(2e-6, 3e-6), 5e-6)
        self.assertEqual(runner.validate_timings(2e-6, 0), 2e-6)

    def test_zero_negative_and_nonfinite_timings_rejected(self):
        for gemm, reduce in ((0, 1e-6), (-1, 0), (math.nan, 0), (math.inf, 0),
                             (1e-6, -1), (1e-6, math.nan), (1e-6, math.inf)):
            with self.subTest(gemm=gemm, reduce=reduce), self.assertRaises(RuntimeError):
                runner.validate_timings(gemm, reduce)


class RunCaseTests(unittest.TestCase):
    case = dict(testcase_id='矩阵甲', m=1, k=128, n=8)

    def test_exact_quantization_recipes_kernel_names_and_timing_accounting(self):
        runtime, (a, b, _, d, ref_d) = make_runtime()
        args = make_args()
        result = runner.run_case(self.case, args, runtime)
        self.assertTrue(result['passed'], result['error'])
        runtime.QuantConfig.assert_called_once_with((32, 32, False, True))
        runtime.QuantConfig.return_value.get_recipes.assert_called_once_with(is_wgrad=False)
        runtime.generate_normal.assert_called_once_with(
            1, 8, 128, runtime.MajorTypeAB.KMajor, runtime.MajorTypeAB.KMajor,
            False, runtime.torch.bfloat16, runtime.KernelType.Kernel1D1D,
            use_ue8m0=True, quant_config=runtime.QuantConfig.return_value,
        )
        self.assertEqual(runtime.deep_gemm.fp8_fp4_gemm_nt.call_count, 1 + args.warmup)
        runtime.deep_gemm.fp8_fp4_gemm_nt.assert_called_with(
            a, b, d, c=None, disable_ue8m0_cast=False,
            recipe=None, recipe_a=(1, 32), recipe_b=(1, 32),
        )
        timer_args, timer_kwargs = runtime.bench_kineto.call_args
        self.assertEqual(timer_args[1], ('sm120_fp8_fp4_gemm_1d1d', 'sm120_split_k_reduce'))
        self.assertEqual(timer_kwargs, dict(num_tests=7, suppress_kineto_output=True, flush_l2=True))
        self.assertEqual(result['elapsed_us'], '5.000')
        self.assertEqual(result['gemm_us'], '2.000')
        self.assertEqual(result['reduce_us'], '3.000')
        self.assertAlmostEqual(float(result['tflops']), round(2 * 1 * 128 * 8 / 5e-6 / 1e12, 3))
        self.assertEqual(result['gbps'], '0.019')

    def test_fp32_hot_cache_replay_has_no_c_or_extra_memory_accounting(self):
        runtime, (a, b, _, d, _) = make_runtime(timing=(2e-6, 0))
        result = runner.run_case(self.case, make_args(out_dtype='fp32', no_flush_l2=True), runtime)
        self.assertTrue(result['passed'], result['error'])
        callback = runtime.bench_kineto.call_args.args[0]
        callback()
        callback()
        for call in runtime.deep_gemm.fp8_fp4_gemm_nt.call_args_list:
            self.assertIsNone(call.kwargs['c'])
            self.assertIs(call.args[2], d)
        d.clone.assert_not_called()
        runtime.QuantConfig.return_value.get_recipes.assert_called_once_with(is_wgrad=False)
        self.assertFalse(runtime.generate_normal.call_args.args[5])
        self.assertIs(runtime.generate_normal.call_args.args[6], runtime.torch.float)
        runtime.count_bytes.assert_called_once_with(a, b, d)
        self.assertFalse(runtime.bench_kineto.call_args.kwargs['flush_l2'])
        self.assertEqual(result['gbps'], '0.048')

    def test_invalid_shape_fails_before_generation(self):
        runtime, _ = make_runtime()
        result = runner.run_case(dict(self.case, k=32), make_args(), runtime)
        self.assertFalse(result['passed'])
        self.assertIn('multiple of 128', result['error'])
        runtime.generate_normal.assert_not_called()

    def test_kernel_failure_captured_with_case_identity(self):
        runtime, _ = make_runtime()
        runtime.deep_gemm.fp8_fp4_gemm_nt.side_effect = RuntimeError('JIT compile failed')
        result = runner.run_case(self.case, make_args(), runtime)
        self.assertFalse(result['passed'])
        self.assertEqual(result['testcase_id'], self.case['testcase_id'])
        self.assertIn('JIT compile failed', result['error'])
        self.assertEqual(result['elapsed_us'], '')
        runtime.bench_kineto.assert_not_called()

    def test_bad_correctness_never_reports_performance(self):
        for diff, max_abs in ((0.01, 0.25), (math.nan, 0.25), (0.001, math.inf)):
            with self.subTest(diff=diff, max_abs=max_abs):
                runtime, _ = make_runtime(diff=diff, max_abs=max_abs)
                result = runner.run_case(self.case, make_args(), runtime)
                self.assertFalse(result['passed'])
                self.assertEqual(result['elapsed_us'], '')
                runtime.bench_kineto.assert_not_called()

    def test_bad_profiler_timing_cannot_be_a_passing_result(self):
        for timing in ((0, 0), (math.nan, 0), (1e-6, math.nan)):
            with self.subTest(timing=timing):
                runtime, _ = make_runtime(timing=timing)
                result = runner.run_case(self.case, make_args(), runtime)
                self.assertFalse(result['passed'])
                self.assertTrue(result['error'])
                self.assertEqual(result['tflops'], '')


if __name__ == '__main__':
    unittest.main(verbosity=2)
