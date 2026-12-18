"""XTier console entry: DeepSeek V4.1 Flash 1214 on 2×NVIDIA H200 141 GB (SM90 Hopper), TP=2.

Hardware topology (one H200 per NUMA node):

  GPU0 -> NUMA node 0 (48 expert threads on >=64-core sockets; adjust to 36 / 24 on smaller sockets)
  GPU1 -> NUMA node 1 (48 expert threads on >=64-core sockets; adjust to 36 / 24 on smaller sockets)

Key SM90 / 2×H200 TP=2 choices (XTier v0.2.3 + SGLang main 22cc4c02cb):
- Hopper SM90 keeps SGLang's native FlashMLA + DeepGEMM (`--fp8-gemm-backend deep_gemm`, `XTIER_FP8_CONFIGS=0`)
  and has 227 KiB/block dynamic shared memory (full 128-wide prefill tiles), while lacking hardware FP4 tensor cores
  (`XTIER_PREFILL_FP4=0`, no `--enable-deepseek-v4-fp4-indexer`).
- In-place mHC prefill (`XTIER_DS_MHC_INPLACE=1`) enabled on SM90+, saving ~1.25 GiB at 32K / 1.88 GiB at 48K per GPU.
- Default `split-full` layout keeps L0..19 100% resident on GPU (`XTIER_CACHE_FULL=0-19`, 67.24 GiB/rank) and places
  140 base -> 192 elastic hot slots on L20..39 (24.51 -> 33.62 GiB/rank). Because `--enable-decoder-swa-bounded-replay`
  skips L20..39 on non-final long-context chunks, intermediate prefill chunks require zero PCIe expert uploads and
  decode halves mailbox round trips (20 layers instead of 40).
- Alternative `uniform` (256->288 slots on all 40 layers) and `native-early` (`XTIER_LAYERS=20-39`, saving ~134.5 GiB
  host RAM by leaving L0..19 on native SGLang Hopper MoE) layouts are exposed directly in the console.
- Note: H200 SM90 has not yet been hardware-benchmarked in upstream XTier; figures shown are architecture-based
  projections pending on-box calibration (including `tools/sps_profile.py` for compact DSpark verification).
"""

import os
from pathlib import Path

from xtier.console.core import (common_options, elastic_option, interleave_option, interleave_tags,
                                kv_offload_args, kv_offload_env, kv_offload_option, kv_offload_tags,
                                share_env, share_option, share_tags)

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run-ds-xtier.sh'
POOL = 2097152


def _common():
    options = common_options('DSpark', threads=('48', '36', '32', '24'), contexts=('1048576', '524288', '262144'))
    context = next(o for o in options if o['key'] == 'context')
    context.update(label='上下文 · KV 池 2M', hint=(
        '单请求上下文上限。加速包开启时所有请求共用的 KV 池保底 2,097,152 token（2M），'
        '多 Agent / 子会话并行不易互相挤出；基线模式按单上下文等大分配。'
        '1M 窗口通过 max_position_embeddings=1049088 与 +512 保留槽兼容 DSpark 超前预测'))
    threads = next(o for o in options if o['key'] == 'threads')
    threads.update(hint=(
        '每 rank 的 CPU 专家线程数（每张 H200 独占一个 NUMA 节点，建议单 socket 物理核数减 8–16）：'
        '64 核/路选 48，48 核/路选 36，32 核/路选 24'))
    return options


MODEL = {
    'id': 'ds41-h200', 'order': 56,
    'name': 'DeepSeek V4.1 Flash 1214 · 2×H200 TP2', 'code': 'DSV4.1-H200',
    'port': 18194, 'served': 'DeepSeek-V4.1-Flash', 'spec': 'DSpark',
    'arch': '40 层 + DSpark 草稿 · 384 专家/层 · TP=2 Hopper SM90 FlashMLA/DeepGEMM + L0–19 全驻 MXFP4',
    'hardware': '2×NVIDIA H200 141GB SM90（一卡一 NUMA 节点）· 双路 AVX-512 BF16 · ≥640 GiB（或 NVMe Engram / native-early）',
    'ready_timeout': 2400,
    'bench': {'kind': 'agent', 'dec': '310–400*', 'pre': '16K–26K*',
              'title': '架构推演预估（*未上机实测，需 H200 实机校验与 sps_profile 标定）：'
                       'L0–19 全驻 + L20–39 140→192 弹性 + ENGRAM=ram + NVLink + DSpark compact；'
                       '代码/Agent 单流预计 310–400 tok/s，长上下文冷 prefill 预计 16K–26K tok/s'},
    'options': _common() + [
        {'key': 'layout', 'label': '显存分层布局', 'default': 'split-full',
         'choices': [['split-full', 'L0–19 全驻 + L20–39 热槽（推荐 · 0 中间块 PCIe 上传）'],
                     ['uniform', '全 40 层均匀 256 热槽（基线对照）'],
                     ['native-early', 'L0–19 原生 SGLang + L20–39 XTier（省 134.5 GiB 主机内存 · 实验）']],
         'hint': 'split-full：前 20 层全驻 H200（67.24 GiB/卡），长文本中间块跳过 L20–39 故零 PCIe 上传，Decode 同步减半；'
                 'uniform：全 40 层均匀 256 槽（89.65 GiB/卡）；'
                 'native-early：仅 XTier 接管 L20–39，L0–19 交还 SGLang 原生 Hopper MoE，适合 512 GiB 内存跑 RAM Engram',
         'off_when': [{'packs': 'off'}]},
        {'key': 'interconnect', 'label': '卡间互联', 'default': 'nvlink',
         'choices': [['nvlink', 'NVLink / P2P（SXM 或 NVLink 桥 · 默认）'],
                     ['pcie', '跨 Socket 无 P2P（禁用 custom-all-reduce + PHB）']],
         'hint': '用 nvidia-smi topo -m 核对：显示 NV12/NV18 保持默认 nvlink；显示 SYS 必须切 pcie，否则 CUDA Graph 捕获会失败'},
        {'key': 'fp8gemm', 'label': 'FP8 GEMM 后端', 'default': 'deep_gemm',
         'choices': [['deep_gemm', 'Hopper 原生 DeepGEMM（推荐）'],
                     ['auto', 'auto（回退兜底）']],
         'hint': 'XTier 内置 fp8_configs/ 无 NVIDIA_H200 表，默认禁用查表直走 Hopper 原生 DeepGEMM；若个别形状报错可切 auto'},
        {'key': 'prefillmode', 'label': '全驻层 Prefill 路径', 'default': 'staged',
         'choices': [['staged', 'staged（HBM3e 解包 BF16 + 128 宽 Tile · 推荐）'],
                     ['packed', 'packed（原地 W4A16 软件解码 · A/B 对照）']],
         'hint': 'H200 无硬件 FP4 张量核，staged 利用 4.8 TB/s HBM3e 异步解包后跑满 989 TFLOPS BF16 Tensor Core；上线后可与 packed 实测 A/B',
         'off_when': [{'packs': 'off'}, {'layout': 'uniform'}, {'layout': 'native-early'}]},
        {'key': 'downprec', 'label': 'MoE Down 精度', 'default': 'tf32',
         'choices': [['tf32', 'TF32（默认 · 稳妥高精度）'],
                     ['bf16', 'BF16（2× H200 算力 · 需跑 copy_test 验收）']],
         'hint': 'H200 BF16 张量核峰值（989 TFLOPS）为 TF32（495 TFLOPS）的 2 倍；切换 bf16 前请用 bench/copy_test.py 确认 0 差异',
         'off_when': [{'packs': 'off'}]},
        {'key': 'verify', 'label': 'DSpark 验证', 'default': 'compact',
         'choices': [['compact', '变长（compact · 上线请先跑 tools/sps_profile.py）'], ['static', '固定（static）']],
         'hint': 'compact 模式未传入本机标定的 SPS_TABLE 时会退化为全宽验证，务必先用 tools/sps_profile.py 在本机 H200 录表',
         'off_when': [{'spec': 'off'}]},
        {'key': 'recall', 'label': '上下文草稿检索', 'default': 'on', 'switch': True,
         'choices': [['on', '开 · 上下文记忆草稿（TP 同步）'], ['off', '关']],
         'hint': '在主机内存索引当前会话与近期回复后缀，经 TP 跨卡同步 recall_hot 预算后送入 DSpark 无损验证',
         'off_when': [{'packs': 'off'}, {'spec': 'off'}]},
        {'key': 'engram', 'label': 'Engram 放置', 'default': 'ram',
         'choices': [['ram', '内存（RAM）· 默认 · ≥640 GiB 主机（native-early ≥512 GiB）'],
                     ['nvme-8', 'NVMe 行存 · 8 GiB 缓存'],
                     ['nvme-16', 'NVMe 行存 · 16 GiB 缓存'],
                     ['nvme-4', 'NVMe 行存 · 4 GiB 缓存']],
         'hint': '内存模式使用原生 --engram-config cpu 常驻主机内存（约 189 GiB，免 NVMe I/O）；内存紧张请选 NVMe 行存'},
        elastic_option('on', '借用 prefill 瞬态显存给热专家：split-full/native-early 将 L20–39 从 140 槽扩至 192 槽（仅 +9.1 GiB）；'
                             'uniform 将全 40 层从 256 槽扩至 288 槽；prefill 前自动归还'),
        {'key': 'chunk', 'label': 'Prefill 分块', 'default': '32768',
         'choices': [['32768', '32K · 推荐'], ['49152', '48K · 显存峰值更高'], ['16384', '16K · 显存余量最大']],
         'hint': '32K 在 H200 140.4 GiB 显存下留有 ~10 GiB 安全余量；48K 可进一步摊薄非全驻层上传，但建议同步观察显存水位',
         'off_when': [{'packs': 'off'}]},
        share_option('off', '长提示读入时 CPU 分担部分专家；2×H200 上默认关（L0–19 全驻无需分担），uniform 模式可按需 A/B'),
        interleave_option([['16', '每块后穿插 16 步 · 推荐'], ['8', '每块后穿插 8 步'], ['32', '每块后穿插 32 步']], '16',
                          '长提示 prefill 每块后强制穿插 N 步 decode，防止并发请求卡顿；H200 32K 块耗时短，16 步即可兼顾低停顿与高吞吐'),
        kv_offload_option(),
    ],
    'notes': [
        {'when': {'packs': 'off'},
         'text': '基线（关加速包）：全 40 层均匀 256 槽、32K 分块、关闭弹性热槽 / Recall / 原地 mHC / 异步预取与 SWA 中间块跳过'},
        {'when': {'layout': 'native-early'}, 'warn': True,
         'text': 'native-early 将 L0–19 交还 SGLang 原生 Hopper MoE，可立省 ~134.5 GiB 主机内存；首次上机请先用 DSPARK=0 与 copy_test.py 验证原生 SM90 MXFP4 路径'},
        {'when': {'packs': 'on', 'chunk': '49152'}, 'warn': True,
         'text': '48K 分块会增加 prefill 瞬态激活峰值（约 +3–4 GiB/卡）；如显存余量低于 6 GiB 请将 XTIER_CACHE_SLOTS 下调约 16–20 槽'},
        {'when': {'engram': 'ram'},
         'text': 'RAM Engram 常驻约占 189 GiB 主机内存（split-full/uniform 总 RSS 约 485–505 GiB；native-early 约 350–370 GiB），主机内存不足 640 GiB（非 native-early）请改选 NVMe 行存'},
    ],
}


def _engram_cache_gib(o):
    return o['engram'].split('-', 1)[1] if o['engram'].startswith('nvme-') else ''


def build(o, port):
    """(environment additions, argv): wire all declared options into run-ds-xtier.sh env and flags."""
    base = o['packs'] == 'off'
    spec = o['spec'] == 'on'
    chunk = '32768' if base else o['chunk']
    layout = 'uniform' if base else o['layout']
    kv_pool = o['context'] if base else str(max(int(o['context']), POOL))
    env = {
        'PORT': str(port),
        'CONTEXT': o['context'],
        'KV_POOL': kv_pool,
        'XTIER_THREADS': o['threads'],
        'DSPARK': '1' if spec else '0',
        'CHUNK': chunk,
        'PREFILL_TOKENS': chunk,
        'LAYOUT': layout,
        'FP8_GEMM': 'auto' if base else o['fp8gemm'],
        'NO_NVLINK': '1' if o['interconnect'] == 'pcie' else '0',
        'PDI': '0' if o['interleave'] == 'off' else o['interleave'],
    }
    if (cache_gib := _engram_cache_gib(o)):
        env.update(ENGRAM='nvme', XTIER_ENGRAM_CACHE_GIB=cache_gib)
    else:
        env['ENGRAM'] = 'ram'
    if base:
        env.update(
            XTIER_FP8_CONFIGS='0',
            XTIER_ENGRAM_PREFETCH='0', XTIER_DRAFT_LMHEAD_FP8='0', XTIER_ENGRAM_LOOKAHEAD='0',
            XTIER_RECALL='0', XTIER_DS_MHC_INPLACE='0', XTIER_DS_WO_A_PREFILL='0',
            XTIER_DS_SKIP_INTERMEDIATE_SWA_REPLAY='0',
            XTIER_CACHE_ELASTIC='0', XTIER_DOWN_PRECISION='tf32',
            XTIER_GPU_PREFILL_MIN='1024', XTIER_HYBRID_PREFILL_MAX='1024',
        )
    else:
        env['XTIER_CACHE_ELASTIC'] = '1' if o['elastic'] == 'on' else '0'
        env['XTIER_DOWN_PRECISION'] = o['downprec']
        if layout == 'split-full':
            env['XTIER_CACHE_PREFILL'] = o['prefillmode']
        if spec:
            env['XTIER_RECALL'] = '1' if o.get('recall', 'on') == 'on' else '0'
        env.update(share_env(o))
    if spec:
        env['SGLANG_RAGGED_VERIFY_MODE'] = o['verify']
        sps_table = os.environ.get('SPS_TABLE', '')
        if o['verify'] == 'compact' and sps_table:
            env['SPS_TABLE'] = sps_table
    model = os.environ.get('XTIER_MODEL_PATH') or os.environ.get('M')
    if model:
        env['M'] = model
    draft = os.environ.get('DRAFT_MODEL')
    if draft:
        env['DRAFT_MODEL'] = draft
    env.update(kv_offload_env(o))
    return env, [str(RUN), *kv_offload_args(o)]


def tags(o):
    """Extra parts of the server's label, reflecting the active card options."""
    out = []
    if o['packs'] == 'on':
        out.append(o['layout'])
        if o['elastic'] == 'on':
            out.append('elastic')
        if o['downprec'] == 'bf16':
            out.append('down-bf16')
    if o['interconnect'] == 'pcie':
        out.append('no-nvlink')
    if o['spec'] == 'on':
        out.append(f"{o['verify']} verify")
    if o['packs'] == 'on':
        if o['spec'] == 'on' and o.get('recall', 'on') == 'on':
            out.append('Recall')
        out += share_tags(o)
    if (cache_gib := _engram_cache_gib(o)):
        out.append(f'Engram NVMe {cache_gib}G')
    return out + interleave_tags(o) + kv_offload_tags(o)
