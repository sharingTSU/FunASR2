#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
# Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)

import unittest
import logging

from funasr.utils.hotword_manager import (
    HotwordManager,
    ModelType,
    RuntimeEnv,
    WeightRange,
    HotwordEntry,
    ConversionLog,
)


class TestHotwordManager(unittest.TestCase):
    """HotwordManager 单元测试"""

    def setUp(self):
        """测试前初始化"""
        logging.basicConfig(level=logging.WARNING)

    def test_init_valid_model_type(self):
        """测试使用有效的模型类型初始化"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        self.assertEqual(manager.model_type, ModelType.CONTEXTUAL_PARAformer)
        self.assertEqual(manager.runtime_env, RuntimeEnv.SDK)

    def test_init_invalid_model_type(self):
        """测试使用无效的模型类型初始化"""
        with self.assertRaises(ValueError):
            HotwordManager(
                model_type="invalid_model",
                runtime_env="sdk"
            )

    def test_init_invalid_runtime_env(self):
        """测试使用无效的运行环境初始化"""
        with self.assertRaises(ValueError):
            HotwordManager(
                model_type="contextual_paraformer",
                runtime_env="invalid_env"
            )

    def test_normalize_basic(self):
        """测试基本的权重归一化"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 4},
            {"text": "达摩院", "weight": 2},
        ]
        
        entries, log = manager.normalize(hotwords)
        
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].text, "阿里云")
        self.assertEqual(entries[0].weight, 4)
        self.assertEqual(entries[0].normalized_weight, 4)
        self.assertEqual(entries[1].text, "达摩院")
        self.assertEqual(entries[1].weight, 2)
        self.assertEqual(entries[1].normalized_weight, 2)
        
        self.assertEqual(log.model_type, "contextual_paraformer")
        self.assertEqual(log.runtime_env, "sdk")
        self.assertEqual(log.original_total_weight, 6)
        self.assertEqual(log.normalized_total_weight, 6)

    def test_normalize_with_out_of_range_high(self):
        """测试超出范围的高权重"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 15},
        ]
        
        entries, log = manager.normalize(hotwords)
        
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].text, "阿里云")
        self.assertEqual(entries[0].weight, 15)
        self.assertEqual(entries[0].normalized_weight, 10.0)
        self.assertEqual(len(entries[0].warnings), 1)
        self.assertIn("高于最大值", entries[0].warnings[0])

    def test_normalize_with_out_of_range_low(self):
        """测试超出范围的低权重"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 0.01},
        ]
        
        entries, log = manager.normalize(hotwords)
        
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].text, "阿里云")
        self.assertEqual(entries[0].weight, 0.01)
        self.assertEqual(entries[0].normalized_weight, 0.1)
        self.assertEqual(len(entries[0].warnings), 1)
        self.assertIn("低于最小值", entries[0].warnings[0])

    def test_strict_mode_raises_error(self):
        """测试严格模式下超出范围抛出异常"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk",
            strict_mode=True
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 15},
        ]
        
        with self.assertRaises(ValueError):
            manager.normalize(hotwords)

    def test_paraformer_no_hotword_support(self):
        """测试基础 Paraformer 不支持热词"""
        manager = HotwordManager(
            model_type="paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 4},
        ]
        
        entries, log = manager.normalize(hotwords)
        
        self.assertEqual(len(entries), 0)
        self.assertEqual(log.original_total_weight, 0.0)
        self.assertEqual(log.normalized_total_weight, 0.0)

    def test_to_string(self):
        """测试转换为字符串"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 4},
            {"text": "达摩院", "weight": 2},
        ]
        
        entries, _ = manager.normalize(hotwords)
        
        result = manager.to_string(entries)
        self.assertEqual(result, "阿里云 达摩院")
        
        result_with_weights = manager.to_string(entries, include_weights=True)
        self.assertEqual(result_with_weights, "阿里云:4 达摩院:2")

    def test_to_list(self):
        """测试转换为列表"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 4},
        ]
        
        entries, _ = manager.normalize(hotwords)
        
        result = manager.to_list(entries)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], "阿里云")
        self.assertEqual(result[0]["weight"], 4)
        self.assertEqual(result[0]["warnings"], [])

    def test_get_weight_info(self):
        """测试获取权重信息"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        info = manager.get_weight_info()
        
        self.assertEqual(info["model_type"], "contextual_paraformer")
        self.assertEqual(info["runtime_env"], "sdk")
        self.assertTrue(info["supports_hotwords"])
        self.assertEqual(info["weight_parameter"], "clas_scale")
        self.assertEqual(info["weight_range"]["min"], 0.1)
        self.assertEqual(info["weight_range"]["max"], 10.0)
        self.assertEqual(info["weight_range"]["default"], 1.0)

    def test_get_supported_models(self):
        """测试获取所有支持的模型"""
        models = HotwordManager.get_supported_models()
        
        self.assertIn("paraformer", models)
        self.assertIn("seaco_paraformer", models)
        self.assertIn("contextual_paraformer", models)
        
        self.assertFalse(models["paraformer"]["supports_hotwords"])
        self.assertTrue(models["seaco_paraformer"]["supports_hotwords"])
        self.assertTrue(models["contextual_paraformer"]["supports_hotwords"])
        
        self.assertIn("env_configs", models["seaco_paraformer"])
        self.assertIn("sdk", models["seaco_paraformer"]["env_configs"])
        self.assertIn("runtime_server", models["seaco_paraformer"]["env_configs"])
        self.assertIn("direct_api", models["seaco_paraformer"]["env_configs"])

    def test_empty_hotwords(self):
        """测试空热词列表"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = []
        
        entries, log = manager.normalize(hotwords)
        
        self.assertEqual(len(entries), 0)
        self.assertEqual(log.original_total_weight, 0.0)

    def test_hotword_without_weight(self):
        """测试没有指定权重的热词"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "阿里云"},
        ]
        
        entries, log = manager.normalize(hotwords)
        
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].text, "阿里云")
        self.assertEqual(entries[0].weight, 1.0)
        self.assertEqual(entries[0].normalized_weight, 1.0)

    def test_hotword_with_empty_text(self):
        """测试空文本的热词"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "", "weight": 4},
            {"text": "阿里云", "weight": 2},
        ]
        
        entries, log = manager.normalize(hotwords)
        
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].text, "阿里云")

    def test_seaco_paraformer_config(self):
        """测试 Seaco Paraformer 配置"""
        manager = HotwordManager(
            model_type="seaco_paraformer",
            runtime_env="sdk"
        )
        
        info = manager.get_weight_info()
        
        self.assertEqual(info["model_type"], "seaco_paraformer")
        self.assertEqual(info["weight_parameter"], "seaco_weight")
        self.assertEqual(info["weight_range"]["min"], 0.01)
        self.assertEqual(info["weight_range"]["max"], 2.0)
        self.assertEqual(info["weight_range"]["default"], 1.0)

    def test_case_insensitive_model_type(self):
        """测试模型类型大小写不敏感"""
        manager1 = HotwordManager(
            model_type="Contextual_Paraformer",
            runtime_env="sdk"
        )
        manager2 = HotwordManager(
            model_type="CONTEXTUAL_PARAFORMER",
            runtime_env="sdk"
        )
        
        self.assertEqual(manager1.model_type, manager2.model_type)

    def test_case_insensitive_runtime_env(self):
        """测试运行环境大小写不敏感"""
        manager1 = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="SDK"
        )
        manager2 = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        self.assertEqual(manager1.runtime_env, manager2.runtime_env)

    def test_runtime_server_scaling(self):
        """测试 Runtime Server 环境的权重缩放"""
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
        
        self.assertEqual(log.original_total_weight, 10.0)
        self.assertEqual(log.scale_factor, 0.2)

    def test_direct_api_wide_range(self):
        """测试 Direct API 环境的宽范围"""
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="direct_api"
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 15.0},
        ]
        
        entries, log = manager.normalize(hotwords)
        
        self.assertEqual(entries[0].normalized_weight, 15.0)
        self.assertEqual(len(entries[0].warnings), 0)


if __name__ == "__main__":
    unittest.main()
