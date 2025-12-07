"""
计算并输出两个 NumPy 数组的 MSE（相对于 0 的均方值）以及两数组差值的 MSE。

用法示例:
        python lfm/test.py a.npy b.npy

脚本假设：
 - 每个输入文件是通过 `numpy.save`/`numpy.savez`/`numpy.savez_compressed` 写入的格式。
 - 对于 .npz 文件，如果内部包含多个数组，可以通过 --key1/--key2 指定要加载的键；
   若不指定且只有一个数组则会自动使用该数组。

输出：打印 arr1 的 MSE、arr2 的 MSE、以及 arr1 与 arr2 差值的 MSE（如果形状不一致，会尝试展平并对齐到最小长度）。
"""

from __future__ import annotations

import argparse
import sys
import numpy as np
from typing import Optional, Tuple


def load_array(path: str, key: Optional[str] = None) -> np.ndarray:
    """从文件加载 numpy 数组，支持 .npy 和 .npz 文件。

    如果 path 指向一个 .npz（NpzFile），且没有指定 key：
      - 若只包含一个数组，返回该数组；
      - 否则抛出错误，要求用户通过 --key1/--key2 指定键名。
    """
    data = np.load(path, allow_pickle=True)
    # np.load for .npy returns ndarray; for .npz returns NpzFile
    if isinstance(data, np.lib.npyio.NpzFile):
        if key is not None:
            if key in data:
                return data[key]
            raise KeyError(f"key '{key}' not found in '{path}'. Available: {list(data.keys())}")
        # no key specified
        keys = list(data.keys())
        if len(keys) == 1:
            return data[keys[0]]
        raise ValueError(f"File '{path}' contains multiple arrays {keys}. Provide --key1/--key2 to choose.")
    # else it's an ndarray
    return data


def mse_of_array(arr: np.ndarray) -> float:
    """计算数组相对于 0 的均方误差（mean squared value）。"""
    arr = np.asarray(arr, dtype=float)
    return float(np.mean(np.square(arr)))


def mse_between_arrays(a: np.ndarray, b: np.ndarray) -> float:
    """计算两数组差的 MSE。如果形状不同，会展平并按最小长度对齐。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape == b.shape:
        return float(np.mean(np.square(a - b)))
    # shapes differ: flatten and align to min length
    fa = a.ravel()
    fb = b.ravel()
    n = min(fa.shape[0], fb.shape[0])
    if n == 0:
        raise ValueError("At least one array is empty after flattening; cannot compute MSE of difference.")
    return float(np.mean(np.square(fa[:n] - fb[:n])))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="计算两个 NumPy 数组的 MSE 与差的 MSE")
    parser.add_argument("file1", help="第一个 numpy 文件 (.npy or .npz)")
    parser.add_argument("file2", help="第二个 numpy 文件 (.npy or .npz)")
    parser.add_argument("--key1", help="如果第一个文件是 .npz，指定要加载的键", default=None)
    parser.add_argument("--key2", help="如果第二个文件是 .npz，指定要加载的键", default=None)
    parser.add_argument("--verbose", "-v", action="store_true", help="打印更多信息")
    parser.add_argument("--example", action="store_true", help="生成随机示例文件并演示计算（不会写入磁盘，直接在内存中运行）")

    args = parser.parse_args(argv)

    if args.example:
        # 生成随机示例并计算
        a = np.random.randn(100, 100)
        b = a + 0.1 * np.random.randn(100, 100)
        print("示例数组生成：a 形状", a.shape, "b 形状", b.shape)
        print(f"MSE(a) = {mse_of_array(a):.6e}")
        print(f"MSE(b) = {mse_of_array(b):.6e}")
        print(f"MSE(a-b) = {mse_between_arrays(a, b):.6e}")
        return 0

    try:
        arr1 = load_array(args.file1, args.key1)
    except Exception as e:
        print(f"读取第一个文件失败: {e}", file=sys.stderr)
        return 2
    try:
        arr2 = load_array(args.file2, args.key2)
    except Exception as e:
        print(f"读取第二个文件失败: {e}", file=sys.stderr)
        return 3

    if args.verbose:
        print(f"加载完成: '{args.file1}' -> shape={getattr(arr1, 'shape', None)}, dtype={getattr(arr1, 'dtype', None)}")
        print(f"加载完成: '{args.file2}' -> shape={getattr(arr2, 'shape', None)}, dtype={getattr(arr2, 'dtype', None)}")

    mse1 = mse_of_array(arr1)
    mse2 = mse_of_array(arr2)

    print(np.max(arr1 - arr2), np.max(arr1), np.max(arr2))
    try:
        msed = mse_between_arrays(arr1, arr2)
    except Exception as e:
        print(f"计算差的 MSE 时出错: {e}", file=sys.stderr)
        return 4

    # 打印结果
    print("结果:")
    print(f"  MSE(file1) = {mse1:.12g}")
    print(f"  MSE(file2) = {mse2:.12g}")
    print(f"  MSE(file1 - file2) = {msed:.12g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
