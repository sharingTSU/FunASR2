#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from funasr.utils.hotword_manager import HotwordManager

print("=" * 60)
print("HotwordManager 快速测试")
print("=" * 60)

print("\n测试 1: 基本用法 - Contextual Paraformer (SDK 环境)")
print("-" * 60)

manager = HotwordManager(
    model_type="contextual_paraformer",
    runtime_env="sdk"
)

hotwords = [
    {"text": "阿里云", "weight": 4},
    {"text": "达摩院", "weight": 2},
]

entries, log = manager.normalize(hotwords)

print(f"输入热词: {hotwords}")
print("归一化后:")
for entry in entries:
    print(f"  - {entry.text}: 原始权重={entry.weight}, 归一化权重={entry.normalized_weight}")

print(f"\n转换日志:")
print(f"  模型类型: {log.model_type}")
print(f"  运行环境: {log.runtime_env}")
print(f"  缩放系数: {log.scale_factor}")
print(f"  原始总权重: {log.original_total_weight}")
print(f"  归一化总权重: {log.normalized_total_weight}")

hotword_str = manager.to_string(entries)
print(f"\n热词字符串 (用于推理): {hotword_str}")

print("\n测试 2: 超出范围的高权重 (自动截断并警告)")
print("-" * 60)

hotwords_high = [{"text": "阿里云", "weight": 15}]
entries, log = manager.normalize(hotwords_high)
print(f"输入权重: 15 (SDK 环境最大值为 10)")
print(f"归一化后权重: {entries[0].normalized_weight}")
print(f"警告信息: {entries[0].warnings}")

print("\n测试 3: 超出范围的低权重 (自动截断并警告)")
print("-" * 60)

hotwords_low = [{"text": "阿里云", "weight": 0.01}]
entries, log = manager.normalize(hotwords_low)
print(f"输入权重: 0.01 (SDK 环境最小值为 0.1)")
print(f"归一化后权重: {entries[0].normalized_weight}")
print(f"警告信息: {entries[0].warnings}")

print("\n测试 4: Seaco Paraformer 配置")
print("-" * 60)

manager_seaco = HotwordManager(
    model_type="seaco_paraformer",
    runtime_env="sdk"
)
info = manager_seaco.get_weight_info()
print(f"模型类型: {info['model_type']}")
print(f"权重参数: {info['weight_parameter']}")
print(f"权重范围: {info['weight_range']['min']} - {info['weight_range']['max']}")
print(f"默认值: {info['weight_range']['default']}")

print("\n测试 5: 获取所有支持的模型配置")
print("-" * 60)
models = HotwordManager.get_supported_models()
for name, config in models.items():
    print(f"\n模型: {name}")
    print(f"  描述: {config['description']}")
    print(f"  支持热词: {config['supports_hotwords']}")
    if config['supports_hotwords']:
        print(f"  权重参数: {config['weight_parameter']}")

print("\n测试 6: 不同运行环境比较")
print("-" * 60)
environments = ["sdk", "runtime_server", "direct_api"]
for env in environments:
    m = HotwordManager(model_type="contextual_paraformer", runtime_env=env)
    info = m.get_weight_info()
    print(f"\n环境: {env}")
    print(f"  权重范围: {info['weight_range']['min']} - {info['weight_range']['max']}")
    print(f"  描述: {info['weight_range']['description']}")

print("\n" + "=" * 60)
print("所有测试完成!")
print("=" * 60)
