"""CPU-only verification of SM90 (NVIDIA H200 Hopper) hook registration and DeepSeek V4.1 H200 TP=2 config wiring.

Verifies without requiring a GPU or SGLang installation:
  1. mhc_sm120.install() registers MHC_POST and MHC_POST_COMBINE_NORM_PREFILL on SM90 (9, 0),
     while keeping SM120/SM100-only hooks (REFRESH_MHC, MHC_MIX_STATS, AUTOTUNE_PREFILL, B12X_OR_CUTLASS) unregistered.
  2. XTIER_DS_MHC_INPLACE=0 cleanly disables MHC_POST_COMBINE_NORM_PREFILL on SM90.
  3. On SM89 (8, 9), MHC_POST registers while MHC_POST_COMBINE_NORM_PREFILL stays off; on SM120 (12, 0), all hooks register.
  4. configs/ds41-h200-tp2/console.py default, uniform, native-early, pcie, nvme, and baseline builds produce the
     expected SM90 environment variables and never emit SM120-only flags.

Usage:
    python tests/ds_sm90_hooks_check.py
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _HookType:
    AROUND = 'AROUND'
    AFTER = 'AFTER'
    REPLACE = 'REPLACE'


class _FakeRegistry:
    def __init__(self):
        self.calls = []

    def register(self, target, fn, hook_type):
        self.calls.append((target, hook_type))


def _load_mhc_module():
    """Import mhc_sm120 with minimal stubs if torch/triton are not installed in a CPU-only CI environment."""
    try:
        from xtier.packs.deepseek_v4 import mhc_sm120
        return mhc_sm120, None
    except ModuleNotFoundError:
        fake_torch = types.ModuleType('torch')
        fake_torch.cuda = types.SimpleNamespace(get_device_capability=lambda *a, **k: (9, 0))
        fake_torch.Tensor = object
        fake_torch.dtype = object
        fake_triton = types.ModuleType('triton')
        fake_triton.jit = lambda fn: fn
        fake_tl = types.ModuleType('triton.language')
        fake_tl.constexpr = object
        fake_triton.language = fake_tl
        stubs = {'torch': fake_torch, 'triton': fake_triton, 'triton.language': fake_tl}
        saved = {k: sys.modules.get(k) for k in stubs}
        sys.modules.update(stubs)
        try:
            mod = importlib.import_module('xtier.packs.deepseek_v4.mhc_sm120')
            return mod, (fake_torch, saved)
        except Exception:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            raise


def _check_mhc_install():
    mhc_sm120, stub_info = _load_mhc_module()
    torch_mod = stub_info[0] if stub_info else sys.modules['torch']
    try:
        # 1. SM90 default: MHC_POST + MHC_POST_COMBINE_NORM_PREFILL only
        with mock.patch.object(torch_mod.cuda, 'get_device_capability', return_value=(9, 0)), \
                mock.patch.dict(os.environ, {'XTIER_DS_MHC_POST_TRITON': '1', 'XTIER_DS_MHC_INPLACE': '1',
                                             'XTIER_DS_MHC_BF16X3': '1', 'XTIER_DS_MXFP8_AUTOTUNE': '1'}):
            reg = _FakeRegistry()
            mhc_sm120.install(reg, _HookType)
            targets = [t for t, _ in reg.calls]
            assert targets == [mhc_sm120.MHC_POST, mhc_sm120.MHC_POST_COMBINE_NORM_PREFILL], targets

        # 2. SM90 opt-out via XTIER_DS_MHC_INPLACE=0
        with mock.patch.object(torch_mod.cuda, 'get_device_capability', return_value=(9, 0)), \
                mock.patch.dict(os.environ, {'XTIER_DS_MHC_POST_TRITON': '1', 'XTIER_DS_MHC_INPLACE': '0'}):
            reg = _FakeRegistry()
            mhc_sm120.install(reg, _HookType)
            targets = [t for t, _ in reg.calls]
            assert targets == [mhc_sm120.MHC_POST], targets

        # 3. SM89 keeps MHC_POST only (in-place norm stays SM90+)
        with mock.patch.object(torch_mod.cuda, 'get_device_capability', return_value=(8, 9)), \
                mock.patch.dict(os.environ, {'XTIER_DS_MHC_POST_TRITON': '1', 'XTIER_DS_MHC_INPLACE': '1'}):
            reg = _FakeRegistry()
            mhc_sm120.install(reg, _HookType)
            targets = [t for t, _ in reg.calls]
            assert targets == [mhc_sm120.MHC_POST], targets

        # 4. SM120 still registers all 6 hooks
        with mock.patch.object(torch_mod.cuda, 'get_device_capability', return_value=(12, 0)), \
                mock.patch.dict(os.environ, {'XTIER_DS_MHC_POST_TRITON': '1', 'XTIER_DS_MHC_INPLACE': '1',
                                             'XTIER_DS_MHC_BF16X3': '1', 'XTIER_DS_MXFP8_AUTOTUNE': '1'}):
            reg = _FakeRegistry()
            mhc_sm120.install(reg, _HookType)
            targets = [t for t, _ in reg.calls]
            assert targets == [
                mhc_sm120.MHC_POST,
                mhc_sm120.MHC_POST_COMBINE_NORM_PREFILL,
                mhc_sm120.REFRESH_MHC,
                mhc_sm120.MHC_MIX_STATS,
                mhc_sm120.AUTOTUNE_PREFILL,
                mhc_sm120.B12X_OR_CUTLASS,
            ], targets
    finally:
        if stub_info:
            _, saved = stub_info
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


def _find_bash() -> str | None:
    """Locate a working POSIX bash executable (skipping an unconfigured Windows WSL shim)."""
    cands = []
    if (b := shutil.which('bash')):
        cands.append(b)
    if os.name == 'nt':
        for p in (r'C:\Program Files\Git\bin\bash.exe', r'C:\Program Files\Git\usr\bin\bash.exe'):
            if Path(p).is_file():
                cands.append(p)
    for cand in cands:
        try:
            r = subprocess.run([cand, '-c', 'echo ok'], capture_output=True, text=True, timeout=5, check=False)
            if r.returncode == 0 and r.stdout.strip() == 'ok':
                return cand
        except OSError:
            continue
    return None


def _check_h200_config():
    from xtier.console import core

    models = core.load_models()
    assert 'ds41-h200' in models, sorted(models)
    with tempfile.TemporaryDirectory(prefix='xtier-h200-check-') as tmpdir:
        console = core.Console(models, tmpdir, runner='setsid', guard_gib=0)
        d = console.defaults('ds41-h200')
        env, argv = console.build('ds41-h200', d)
        assert env['LAYOUT'] == 'split-full' and env['FP8_GEMM'] == 'deep_gemm'
        assert env['NO_NVLINK'] == '0' and env['ENGRAM'] == 'ram'
        assert env['XTIER_CACHE_PREFILL'] == 'staged' and env['XTIER_CACHE_ELASTIC'] == '1'
        assert env['XTIER_RECALL'] == '1' and env['DSPARK'] == '1'

        env_pcie = console.build('ds41-h200', {**d, 'interconnect': 'pcie', 'engram': 'nvme-8'})[0]
        assert env_pcie['NO_NVLINK'] == '1' and env_pcie['ENGRAM'] == 'nvme' and env_pcie['XTIER_ENGRAM_CACHE_GIB'] == '8'

        env_native = console.build('ds41-h200', {**d, 'layout': 'native-early'})[0]
        assert env_native['LAYOUT'] == 'native-early' and 'XTIER_CACHE_PREFILL' not in env_native

        env_base = console.build('ds41-h200', {**d, 'packs': 'off'})[0]
        assert env_base['LAYOUT'] == 'uniform' and env_base['FP8_GEMM'] == 'auto'
        assert env_base['XTIER_DS_MHC_INPLACE'] == '0' and env_base['XTIER_CACHE_ELASTIC'] == '0'

    # Dry-run the shell script directly when a working bash is available
    bash = _find_bash()
    if bash:
        run_sh = ROOT / 'configs' / 'ds41-h200-tp2' / 'run-ds-xtier.sh'
        dry_env = {**os.environ, 'M': '/tmp/fake-ds41-1214', 'DRYRUN': '1', 'DSPARK': '1', 'NO_NVLINK': '0'}
        res = subprocess.run([bash, str(run_sh)], env=dry_env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr
        flags = res.stdout.splitlines()
        assert '--tp-size' in flags and '--fp8-gemm-backend' in flags
        assert flags[flags.index('--fp8-gemm-backend') + 1] == 'deep_gemm'
        assert '--enable-deepseek-v4-fp4-indexer' not in flags
        assert '--speculative-dspark-align-verify-tokens-to-graph-tier' not in flags
        assert '--disable-custom-all-reduce' not in flags

        dry_pcie = {**dry_env, 'NO_NVLINK': '1', 'LAYOUT': 'native-early', 'ENGRAM': 'nvme'}
        res_pcie = subprocess.run([bash, str(run_sh)], env=dry_pcie, capture_output=True, text=True, check=False)
        assert res_pcie.returncode == 0, res_pcie.stderr
        flags_pcie = res_pcie.stdout.splitlines()
        assert '--disable-custom-all-reduce' in flags_pcie
        assert '--engram-config' not in flags_pcie

        # Dry-run offline bundle packager & container launcher
        offline_dir = ROOT / 'configs' / 'ds41-h200-tp2' / 'offline'
        res_pack = subprocess.run(
            [bash, str(offline_dir / 'pack_offline_bundle.sh')],
            env={**os.environ, 'DRYRUN': '1'}, capture_output=True, text=True, check=False,
        )
        assert res_pack.returncode == 0, res_pack.stderr
        assert 'DRIVER_VER=595.112.13' in res_pack.stdout

        res_start = subprocess.run(
            [bash, str(offline_dir / 'start_container.sh')],
            env={**os.environ, 'MODEL_DIR': '/tmp/fake-ds41-1214', 'DRYRUN': '1'},
            capture_output=True, text=True, check=False,
        )
        assert res_start.returncode == 0, res_start.stderr
        start_args = res_start.stdout.splitlines()
        assert '--ipc=host' in start_args and 'memlock=-1' in start_args and '--cap-add=SYS_NICE' in start_args
        assert any(a.endswith(':/opt/src/xtier/xtier/engine/lib') for a in start_args)

        # Dry-run systemd entrypoint & installer and verify key unit directives
        systemd_dir = offline_dir / 'systemd'
        res_entry = subprocess.run(
            [bash, str(systemd_dir / 'service_entrypoint.sh')],
            env={**os.environ, 'REPO_ROOT': str(ROOT), 'M': '/tmp/fake-ds41-1214', 'DRYRUN': '1'},
            capture_output=True, text=True, check=False,
        )
        assert res_entry.returncode == 0, res_entry.stderr
        assert '--fp8-gemm-backend' in res_entry.stdout and '--tp-size' in res_entry.stdout

        res_inst = subprocess.run(
            [bash, str(systemd_dir / 'install_systemd_service.sh')],
            env={**os.environ, 'DRYRUN': '1'}, capture_output=True, text=True, check=False,
        )
        assert res_inst.returncode == 0, res_inst.stderr
        assert 'UNIT_DST=/etc/systemd/system/ds41-h200-xtier.service' in res_inst.stdout

        unit_text = (systemd_dir / 'ds41-h200-xtier.service').read_text(encoding='utf-8')
        for required in (
            'CPUWeight=10000',
            'LimitMEMLOCK=infinity',
            'After=network-online.target',
            'docker.service',
            'nvidia-persistenced.service',
            'service_entrypoint.sh',
            'WantedBy=multi-user.target',
        ):
            assert required in unit_text, f'missing {required} in ds41-h200-xtier.service'


def main() -> None:
    try:
        _check_mhc_install()
        _check_h200_config()
        print('PASS: ds_sm90_hooks_check (SM90 mhc_sm120 hooks + ds41-h200-tp2 config & DRYRUN)')
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f'FAIL: {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()
