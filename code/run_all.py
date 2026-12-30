# -*- coding: utf-8 -*-
"""一键复现 PPT 里的全部实验（按依赖顺序调用各脚本）。

用法：
    python run_all.py                 # 全量（约 20–40 分钟，取决于 CPU）
    python run_all.py --quick         # 冒烟：只跑小规模，结果不可用于报告
    python run_all.py --skip-heavy    # 跳过 BiLSTM 训练（run_compare / run_final3）

注意：
  * 全量运行会**覆盖** `输出/` 下的同名结果文件（结果应与目录里自带的产物一致，
    因为种子、划分、超参都固定）。
  * 想保留自带产物，先把 `输出/` 复制一份再跑。
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd, title):
    print(f"\n{'='*72}\n>> {title}\n   {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(HERE))
    print(f"<< {title} 完成，用时 {time.perf_counter()-t0:.1f}s，退出码 {r.returncode}",
          flush=True)
    if r.returncode != 0:
        raise SystemExit(f"{title} 失败，退出码 {r.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="小规模冒烟")
    ap.add_argument("--skip-heavy", action="store_true", help="跳过 BiLSTM 训练")
    args = ap.parse_args()

    t_all = time.perf_counter()
    run([PY, "step1_data_check.py"], "数据检查（PPT 第 3 页）")
    run([PY, "step0_trend_check.py"], "多站 PM2.5 趋势（PPT 第 3 页配图）")
    run([PY, "run_apal_decomp.py"], "APAL 分解：A/B/C/D（PPT 第 12、13 页）")
    run([PY, "paired_decomp.py"], "分解的配对检验（PPT 第 13、14 页）")

    if not args.skip_heavy:
        run([PY, "run_compare.py"] + (["--quick"] if args.quick else []),
            "公平对比：非对称 BiLSTM（PPT 第 9 页第 2 列）")
        run([PY, "run_final3.py", "--rule", "1se"]
            + (["--quick", "--stations", "Aotizhongxin"] if args.quick else []),
            "主实验：BiLSTM 对称 / HGB / HGB+APAL（PPT 第 9、10、11 页）")
        run([PY, "make_aoti_table.py"], "合并四方法出表出图（PPT 第 9、10、11 页）")

    run([PY, "run_classic_blockgap.py", "--fit-on", "train"], "经典插补对照：训练期拟合（PPT 第 15 页）")
    run([PY, "run_classic_blockgap.py", "--fit-on", "test"], "经典插补对照：同期拟合（PPT 第 15 页脚注）")

    print(f"\n全部完成，总用时 {time.perf_counter()-t_all:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
