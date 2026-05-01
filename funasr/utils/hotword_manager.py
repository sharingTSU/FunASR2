#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
# Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelType(Enum):
    PARAformer = "paraformer"
    SEACO_PARAformer = "seaco_paraformer"
    CONTEXTUAL_PARAformer = "contextual_paraformer"


class RuntimeEnv(Enum):
    SDK = "sdk"
    RUNTIME_SERVER = "runtime_server"
    DIRECT_API = "direct_api"


@dataclass
class WeightRange:
    min_val: float
    max_val: float
    default_val: float
    description: str = ""


@dataclass
class HotwordEntry:
    text: str
    weight: float
    normalized_weight: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class ConversionLog:
    model_type: str
    runtime_env: str
    scale_factor: float
    original_total_weight: float
    normalized_total_weight: float
    entries: List[Dict[str, Any]] = field(default_factory=list)


MODEL_WEIGHT_CONFIGS = {
    ModelType.PARAformer: {
        "description": "基础 Paraformer 模型，不支持热词权重",
        "supports_hotwords": False,
    },
    ModelType.CONTEXTUAL_PARAformer: {
        "description": "Contextual Paraformer 模型，使用 clas_scale 参数",
        "supports_hotwords": True,
        "weight_param": "clas_scale",
        RuntimeEnv.SDK: WeightRange(
            min_val=0.1,
            max_val=10.0,
            default_val=1.0,
            description="SDK 环境推荐权重范围: 0.1 - 10.0"
        ),
        RuntimeEnv.RUNTIME_SERVER: WeightRange(
            min_val=0.5,
            max_val=5.0,
            default_val=1.0,
            description="Runtime Server 环境推荐权重范围: 0.5 - 5.0"
        ),
        RuntimeEnv.DIRECT_API: WeightRange(
            min_val=0.1,
            max_val=20.0,
            default_val=1.0,
            description="Direct API 环境推荐权重范围: 0.1 - 20.0"
        ),
    },
    ModelType.SEACO_PARAformer: {
        "description": "Seaco Paraformer 模型，使用 seaco_weight 参数",
        "supports_hotwords": True,
        "weight_param": "seaco_weight",
        RuntimeEnv.SDK: WeightRange(
            min_val=0.01,
            max_val=2.0,
            default_val=1.0,
            description="SDK 环境推荐权重范围: 0.01 - 2.0 (训练默认 0.01, 推理默认 1.0)"
        ),
        RuntimeEnv.RUNTIME_SERVER: WeightRange(
            min_val=0.1,
            max_val=1.5,
            default_val=1.0,
            description="Runtime Server 环境推荐权重范围: 0.1 - 1.5"
        ),
        RuntimeEnv.DIRECT_API: WeightRange(
            min_val=0.01,
            max_val=3.0,
            default_val=1.0,
            description="Direct API 环境推荐权重范围: 0.01 - 3.0"
        ),
    },
}


class HotwordManager:
    """
    HotwordManager - 兼容多版本权重体系的热词管理器
    
    功能:
    1. 支持不同模型类型 (paraformer, seaco_paraformer, contextual_paraformer)
    2. 支持不同运行环境 (sdk, runtime_server, direct_api)
    3. 自动归一化热词权重到目标环境的有效范围
    4. 记录转换日志，包含权重缩放系数
    5. 对超出范围的权重提供警告和建议修正值
    
    用法示例:
        manager = HotwordManager(
            model_type="contextual_paraformer",
            runtime_env="sdk"
        )
        
        hotwords = [
            {"text": "阿里云", "weight": 4},
            {"text": "达摩院", "weight": 2},
        ]
        
        normalized_hotwords, conversion_log = manager.normalize(hotwords)
        
        # 输出热词字符串（用于推理）
        hotword_str = manager.to_string(normalized_hotwords)
    """
    
    def __init__(
        self,
        model_type: str = "contextual_paraformer",
        runtime_env: str = "sdk",
        auto_normalize: bool = True,
        strict_mode: bool = False,
    ):
        """
        初始化 HotwordManager
        
        Args:
            model_type: 目标模型类型
                - "paraformer": 基础模型，不支持热词
                - "seaco_paraformer": Seaco Paraformer
                - "contextual_paraformer": Contextual Paraformer (默认)
            runtime_env: 目标运行环境
                - "sdk": Python SDK 环境 (默认)
                - "runtime_server": 运行时服务器环境
                - "direct_api": 直接 API 调用环境
            auto_normalize: 是否自动归一化权重 (默认 True)
            strict_mode: 严格模式，如果为 True，超出范围的权重会抛出异常 (默认 False)
        """
        try:
            self.model_type = ModelType(model_type.lower())
        except ValueError:
            raise ValueError(
                f"不支持的模型类型: {model_type}. "
                f"支持的类型: {[t.value for t in ModelType]}"
            )
        
        try:
            self.runtime_env = RuntimeEnv(runtime_env.lower())
        except ValueError:
            raise ValueError(
                f"不支持的运行环境: {runtime_env}. "
                f"支持的环境: {[e.value for e in RuntimeEnv]}"
            )
        
        self.auto_normalize = auto_normalize
        self.strict_mode = strict_mode
        self.config = MODEL_WEIGHT_CONFIGS[self.model_type]
        
        if self.config["supports_hotwords"]:
            self.weight_range = self.config[self.runtime_env]
        else:
            self.weight_range = None
        
        logger.info(
            f"HotwordManager 初始化完成: "
            f"模型类型={self.model_type.value}, "
            f"运行环境={self.runtime_env.value}"
        )
    
    def normalize(
        self,
        hotwords: List[Dict[str, Any]],
    ) -> Tuple[List[HotwordEntry], ConversionLog]:
        """
        归一化热词权重
        
        Args:
            hotwords: 热词列表，格式为:
                [
                    {"text": "阿里云", "weight": 4},
                    {"text": "达摩院", "weight": 2},
                ]
                
        Returns:
            Tuple[List[HotwordEntry], ConversionLog]: 
                - 归一化后的热词条目列表
                - 转换日志
        """
        if not self.config["supports_hotwords"]:
            logger.warning(
                f"模型 {self.model_type.value} 不支持热词功能，"
                f"热词将被忽略"
            )
            empty_log = ConversionLog(
                model_type=self.model_type.value,
                runtime_env=self.runtime_env.value,
                scale_factor=1.0,
                original_total_weight=0.0,
                normalized_total_weight=0.0,
                entries=[]
            )
            return [], empty_log
        
        if not hotwords:
            logger.warning("热词列表为空")
            empty_log = ConversionLog(
                model_type=self.model_type.value,
                runtime_env=self.runtime_env.value,
                scale_factor=1.0,
                original_total_weight=0.0,
                normalized_total_weight=0.0,
                entries=[]
            )
            return [], empty_log
        
        entries = []
        original_total = 0.0
        normalized_total = 0.0
        
        for hw in hotwords:
            text = hw.get("text", "")
            weight = hw.get("weight", self.weight_range.default_val)
            
            if not text:
                logger.warning("发现空文本的热词，已跳过")
                continue
            
            entry = HotwordEntry(text=text, weight=weight)
            original_total += weight
            
            normalized_weight = self._normalize_single_weight(weight, entry)
            entry.normalized_weight = normalized_weight
            normalized_total += normalized_weight
            
            entries.append(entry)
        
        scale_factor = self._calculate_scale_factor(entries, original_total)
        
        if self.auto_normalize and scale_factor != 1.0:
            logger.info(f"应用权重缩放系数: {scale_factor}")
            for entry in entries:
                entry.normalized_weight = entry.normalized_weight * scale_factor
            normalized_total *= scale_factor
        
        log = self._create_conversion_log(
            entries, original_total, normalized_total, scale_factor
        )
        
        return entries, log
    
    def _normalize_single_weight(
        self,
        weight: float,
        entry: HotwordEntry,
    ) -> float:
        """
        归一化单个权重值
        
        Args:
            weight: 原始权重
            entry: 热词条目（用于记录警告）
            
        Returns:
            float: 归一化后的权重
        """
        weight_range = self.weight_range
        
        if weight < weight_range.min_val:
            warning_msg = (
                f"热词 '{entry.text}' 的权重 {weight} 低于最小值 {weight_range.min_val}. "
                f"建议修正值: {max(weight, weight_range.min_val)}"
            )
            entry.warnings.append(warning_msg)
            logger.warning(warning_msg)
            
            if self.strict_mode:
                raise ValueError(warning_msg)
        
        if weight > weight_range.max_val:
            warning_msg = (
                f"热词 '{entry.text}' 的权重 {weight} 高于最大值 {weight_range.max_val}. "
                f"建议修正值: {min(weight, weight_range.max_val)}"
            )
            entry.warnings.append(warning_msg)
            logger.warning(warning_msg)
            
            if self.strict_mode:
                raise ValueError(warning_msg)
        
        clamped_weight = max(
            weight_range.min_val,
            min(weight, weight_range.max_val)
        )
        
        return clamped_weight
    
    def _calculate_scale_factor(
        self,
        entries: List[HotwordEntry],
        original_total: float,
    ) -> float:
        """
        计算权重缩放系数
        
        根据目标环境的特点，决定是否需要整体缩放权重
        """
        if not entries or original_total == 0:
            return 1.0
        
        default_total = self.weight_range.default_val * len(entries)
        
        if self.model_type == ModelType.SEACO_PARAformer:
            if self.runtime_env == RuntimeEnv.SDK:
                max_allowed = self.weight_range.max_val * len(entries)
                if original_total > max_allowed:
                    return max_allowed / original_total
        
        if self.model_type == ModelType.CONTEXTUAL_PARAformer:
            if self.runtime_env == RuntimeEnv.RUNTIME_SERVER:
                avg_weight = original_total / len(entries)
                target_avg = self.weight_range.default_val
                if abs(avg_weight - target_avg) > target_avg * 0.5:
                    return target_avg / avg_weight if avg_weight > 0 else 1.0
        
        return 1.0
    
    def _create_conversion_log(
        self,
        entries: List[HotwordEntry],
        original_total: float,
        normalized_total: float,
        scale_factor: float,
    ) -> ConversionLog:
        """
        创建转换日志
        """
        log_entries = []
        for entry in entries:
            log_entries.append({
                "text": entry.text,
                "original_weight": entry.weight,
                "normalized_weight": entry.normalized_weight,
                "warnings": entry.warnings.copy() if entry.warnings else [],
            })
        
        return ConversionLog(
            model_type=self.model_type.value,
            runtime_env=self.runtime_env.value,
            scale_factor=scale_factor,
            original_total_weight=original_total,
            normalized_total_weight=normalized_total,
            entries=log_entries,
        )
    
    def to_string(
        self,
        entries: List[HotwordEntry],
        use_normalized_weight: bool = True,
        include_weights: bool = False,
    ) -> str:
        """
        将热词列表转换为字符串格式（用于模型推理）
        
        Args:
            entries: 热词条目列表
            use_normalized_weight: 是否使用归一化后的权重
            include_weights: 是否在字符串中包含权重
            
        Returns:
            str: 空格分隔的热词字符串
        """
        if not entries:
            return ""
        
        if include_weights:
            parts = []
            for entry in entries:
                weight = entry.normalized_weight if use_normalized_weight else entry.weight
                parts.append(f"{entry.text}:{weight}")
            return " ".join(parts)
        else:
            return " ".join([entry.text for entry in entries])
    
    def to_list(
        self,
        entries: List[HotwordEntry],
        use_normalized_weight: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        将热词条目转换为字典列表
        
        Args:
            entries: 热词条目列表
            use_normalized_weight: 是否使用归一化后的权重
            
        Returns:
            List[Dict]: 热词字典列表
        """
        result = []
        for entry in entries:
            weight = entry.normalized_weight if use_normalized_weight else entry.weight
            result.append({
                "text": entry.text,
                "weight": weight,
                "warnings": entry.warnings.copy() if entry.warnings else [],
            })
        return result
    
    def get_weight_info(self) -> Dict[str, Any]:
        """
        获取当前配置的权重信息
        
        Returns:
            Dict: 包含权重范围、默认值等信息的字典
        """
        if not self.config["supports_hotwords"]:
            return {
                "model_type": self.model_type.value,
                "supports_hotwords": False,
                "description": self.config["description"],
            }
        
        return {
            "model_type": self.model_type.value,
            "runtime_env": self.runtime_env.value,
            "supports_hotwords": True,
            "weight_parameter": self.config["weight_param"],
            "weight_range": {
                "min": self.weight_range.min_val,
                "max": self.weight_range.max_val,
                "default": self.weight_range.default_val,
                "description": self.weight_range.description,
            },
            "auto_normalize": self.auto_normalize,
            "strict_mode": self.strict_mode,
        }
    
    @staticmethod
    def get_supported_models() -> Dict[str, Dict[str, Any]]:
        """
        获取所有支持的模型类型及其配置
        
        Returns:
            Dict: 模型配置信息
        """
        result = {}
        for model_type, config in MODEL_WEIGHT_CONFIGS.items():
            model_info = {
                "description": config["description"],
                "supports_hotwords": config["supports_hotwords"],
            }
            if config["supports_hotwords"]:
                model_info["weight_parameter"] = config["weight_param"]
                model_info["env_configs"] = {}
                for env in RuntimeEnv:
                    weight_range = config[env]
                    model_info["env_configs"][env.value] = {
                        "min": weight_range.min_val,
                        "max": weight_range.max_val,
                        "default": weight_range.default_val,
                        "description": weight_range.description,
                    }
            result[model_type.value] = model_info
        return result
