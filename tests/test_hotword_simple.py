#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from funasr.utils.hotword_manager import (
    HotwordManager,
    ModelType,
    RuntimeEnv,
)


def test_basic_usage():
    """测试基本用法"""
    print("=" * 60)
    print("测试 1: 基本用法")
    print("=" * 60)
    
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
    print(f"归一化后:")
    for entry in entries:
        print(f"  - {entry.text}: 原始权重={entry.weight}, 归一化权重={entry.normalized_weight}")
    
    print(f"\n转换日志:")
    print(f"  模型类型: {log.model_type}")
    print(f"  运行环境: {log.runtime_env}")
    print(f"  缩放系数: {log.scale_factor}")
    print(f"  原始总权重: {log.original_total_weight}")
    print(f"  归一化总权重: {log.normalized_total_weight}")
    
    hotword_str = manager.to_string(entries)
    print(f"\n热词字符串: {hotword_str}")
    
    assert len(entries) == 2
    assert entries[0].normalized_weight == 4
    assert entries[1].normalized_weight == 2
    print("✓ 测试通过\n")


def test_out_of_range_high():
    """测试超出范围的高权重"""
    print("=" * 60)
    print("测试 2: 超出范围的高权重 (自动截断并警告)")
    print("=" * 60)
    
    manager = HotwordManager(
        model_type="contextual_paraformer",
        runtime_env="sdk"
    )
    
    hotwords = [
        {"text": "阿里云", "weight": 15},
    ]
    
    entries, log = manager.normalize(hotwords)
    
    print(f"输入权重: 15 (SDK 环境最大值为 10)")
    print(f"归一化后权重: {entries[0].normalized_weight}")
    print(f"警告信息: {entries[0].warnings}")
    
    assert entries[0].normalized_weight == 10.0
    assert len(entries[0].warnings) == 1
    print("✓ 测试通过\n")


def test_out_of_range_low():
    """测试超出范围的低权重"""
    print("=" * 60)
    print("测试 3: 超出范围的低权重 (自动截断并警告)")
    print("=" * 60)
    
    manager = HotwordManager(
        model_type="contextual_paraformer",
        runtime_env="sdk"
    )
    
    hotwords = [
        {"text": "阿里云", "weight": 0.01},
    ]
    
    entries, log = manager.normalize(hotwords)
    
    print(f"输入权重: 0.01 (SDK 环境最小值为 0.1)")
    print(f"归一化后权重: {entries[0].normalized_weight}")
    print(f"警告信息: {entries[0].warnings}")
    
    assert entries[0].normalized_weight == 0.1
    assert len(entries[0].warnings) == 1
    print("✓ 测试通过\n")


def test_strict_mode():
    """测试严格模式"""
    print("=" * 60)
    print("测试 4: 严格模式 (超出范围抛出异常)")
    print("=" * 60)
    
    manager = HotwordManager(
        model_type="contextual_paraformer",
        runtime_env="sdk",
        strict_mode=True
    )
    
    hotwords = [
        {"text": "阿里云", "weight": 15},
    ]
    
    try:
        entries, log = manager.normalize(hotwords)
        print("✗ 应该抛出异常但没有")
        assert False
    except ValueError as e:
        print(f"正确抛出异常: {e}")
        print("✓ 测试通过\n")


def test_paraformer_no_hotword():
    """测试基础 Paraformer 不支持热词"""
    print("=" * 60)
    print("测试 5: 基础 Paraformer 不支持热词")
    print("=" * 60)
    
    manager = HotwordManager(
        model_type="paraformer",
        runtime_env="sdk"
    )
    
    hotwords = [
        {"text": "阿里云", "weight": 4},
    ]
    
    entries, log = manager.normalize(hotwords)
    
    print(f"输入热词: {hotwords}")
    print(f"返回的热词条目数: {len(entries)}")
    print(f"模型支持热词: {manager.config['supports_hotwords']}")
    
    assert len(entries) == 0
    print("✓ 测试通过\n")


def test_seaco_paraformer():
    """测试 Seaco Paraformer"""
    print("=" * 60)
    print("测试 6: Seaco Paraformer 配置")
    print("=" * 60)
    
    manager = HotwordManager(
        model_type="seaco_paraformer",
        runtime_env="sdk"
    )
    
    info = manager.get_weight_info()
    
    print(f"模型类型: {info['model_type']}")
    print(f"权重参数: {info['weight_parameter']}")
    print(f"权重范围: {info['weight_range']['min']} - {info['weight_range']['max']}")
    print(f"默认值: {info['weight_range']['default']}")
    
    assert info["weight_parameter"] == "seaco_weight"
    assert info["weight_range"]["min"] == 0.01
    assert info["weight_range"]["max"] == 2.0
    print("✓ 测试通过\n")


def test_get_supported_models():
    """测试获取所有支持的模型"""
    print("=" * 60)
    print("测试 7: 获取所有支持的模型配置")
    print("=" * 60)
    
    models = HotwordManager.get_supported_models()
    
    for model_name, config in models.items():
        print(f"\n模型: {model_name}")
        print(f"  描述: {config['description']}")
        print(f"  支持热词: {config['supports_hotwords']}")
        if config["supports_hotwords"]:
            print(f"  权重参数: {config['weight_parameter']}")
            print(f"  环境配置:")
            for env, env_config in config["env_configs"].items():
                print(f"    - {env}: {env_config['min']} - {env_config['max']} (默认: {env_config['default']})")
    
    assert "paraformer" in models
    assert "seaco_paraformer" in models
    assert "contextual_paraformer" in models
    print("\n✓ 测试通过\n")


def test_runtime_server_scaling():
    """测试 Runtime Server 环境的权重缩放"""
    print("=" * 60)
    print("测试 8: Runtime Server 环境的权重自动缩放")
    print("=" * 60)
    
    manager = HotwordManager(
        model_type="contextual_paraformer",
        runtime_env="runtime_server",
        auto_normalize=True
    )
    
    hotwords = [
        {"text": "阿里云", "weight": 5.0},
        {"text": "达摩院", "weight": 5.0},
    ]
    
    entries, log = manager.normalize(hotwords)
    
    print(f"输入热词权重: {[5.0, 5.0]}")
    print(f"平均权重: 5.0 (目标默认值: 1.0)")
    print(f"缩放系数: {log.scale_factor}")
    print(f"归一化后权重: {[e.normalized_weight for e in entries]}")
    
    assert log.scale_factor == 0.2
    print("✓ 测试通过\n")


def test_different_environments():
    """测试不同运行环境的权重范围"""
    print("=" * 60)
    print("测试 9: 不同运行环境的权重范围比较")
    print("=" * 60)
    
    environments = ["sdk", "runtime_server", "direct_api"]
    
    for env in environments:
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env=env
        )
        info = manager.get_weight_info()
        print(f"\n环境: {env}")
        print(f"  权重范围: {info['weight_range']['min']} - {info['weight_range']['max']}")
        print(f"  描述: {info['weight_range']['description']}")
    
    print("\n✓ 测试通过\n")


def test_to_list():
    """测试转换为列表格式"""
    print("=" * 60)
    print("测试 10: 转换为字典列表格式")
    print("=" * 60)
    
    manager = HotwordManager(
        model_type="contextual_paraformer",
        runtime_env="sdk"
    )
    
    hotwords = [
        {"text": "阿里云", "weight": 4},
        {"text": "达摩院", "weight": 15},
    ]
    
    entries, log = manager.normalize(hotwords)
    
    result = manager.to_list(entries)
    
    print(f"输入: {hotwords}")
    print(f"输出列表:")
    for item in result:
        print(f"  {item}")
    
    assert len(result) == 2
    assert result[0]["text"] == "阿里云"
    assert result[0]["weight"] == 4
    assert result[1]["text"] == "达摩院"
    assert result[1]["weight"] == 10.0
    assert len(result[1]["warnings"]) == 1
    print("✓ 测试通过\n")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("HotwordManager 单元测试")
    print("=" * 60 + "\n")
    
    test_basic_usage()
    test_out_of_range_high()
    test_out_of_range_low()
    test_strict_mode()
    test_paraformer_no_hotword()
    test_seaco_paraformer()
    test_get_supported_models()
    test_runtime_server_scaling()
    test_different_environments()
    test_to_list()
    
    print("=" * 60)
    print("所有测试通过! ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
