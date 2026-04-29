import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from transformers import BertTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers library not available")

from utils.predictor import (
    MedicalNERPredictor, predict_medical_entity,
    PredictionResult, Entity, get_predictor
)
from utils.label_utils import (
    LabelConverter, EntityExtractor, DataProcessor,
    get_default_entity_extractor
)

try:
    from graph.ac_matcher.aho_corasick import (
        ACMatcher, MatchResult, get_default_medical_entities
    )
    AC_MATCHER_AVAILABLE = True
except ImportError:
    AC_MATCHER_AVAILABLE = False
    logger.warning("AC matcher not available")


@dataclass
class CombinedEntity:
    text: str
    entity_type: str
    start: int
    end: int
    source: str
    confidence: float = 1.0
    score: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "entity_type": self.entity_type,
            "start": self.start,
            "end": self.end,
            "source": self.source,
            "confidence": self.confidence,
            "score": self.score
        }


@dataclass
class CombinedPredictionResult:
    text: str
    entities: List[CombinedEntity]
    ac_entities: List[Dict[str, Any]]
    ner_entities: List[Dict[str, Any]]
    statistics: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "entities": [e.to_dict() for e in self.entities],
            "ac_entities": self.ac_entities,
            "ner_entities": self.ner_entities,
            "statistics": self.statistics
        }


class NERPipeline:
    def __init__(self,
                 model_path: Optional[str] = None,
                 bert_model_name: str = 'bert-base-chinese',
                 use_ac_matcher: bool = True,
                 device: Optional[str] = None):
        
        self.bert_model_name = bert_model_name
        self.use_ac_matcher = use_ac_matcher
        
        self.predictor: Optional[MedicalNERPredictor] = None
        self.ac_matcher: Optional[ACMatcher] = None
        self.entity_extractor = get_default_entity_extractor()
        
        self._initialized = False
        
        self._initialize(model_path, bert_model_name, device)
    
    def _initialize(self,
                   model_path: Optional[str],
                   bert_model_name: str,
                   device: Optional[str]):
        logger.info("Initializing NER Pipeline...")
        
        if TRANSFORMERS_AVAILABLE:
            logger.info("Initializing BERT+LSTM+CRF NER model...")
            try:
                self.predictor = MedicalNERPredictor(
                    model_path=model_path,
                    bert_model_name=bert_model_name,
                    device=device
                )
                logger.info(f"BERT NER model initialized. "
                           f"Model loaded: {self.predictor.is_model_loaded()}")
            except Exception as e:
                logger.error(f"Failed to initialize BERT NER model: {e}")
                import traceback
                traceback.print_exc()
        else:
            logger.warning("transformers not available. BERT NER model disabled.")
        
        if self.use_ac_matcher and AC_MATCHER_AVAILABLE:
            logger.info("Initializing Aho-Corasick matcher...")
            try:
                self.ac_matcher = ACMatcher()
                logger.info(f"AC matcher initialized with {self.ac_matcher.size()} entities")
            except Exception as e:
                logger.error(f"Failed to initialize AC matcher: {e}")
        else:
            logger.warning("AC matcher disabled or not available.")
        
        self._initialized = True
        logger.info("NER Pipeline initialization complete.")
    
    def predict_with_ner(self, text: str) -> List[Entity]:
        if self.predictor is None:
            logger.warning("NER predictor not available")
            return []
        
        result = self.predictor.predict(text)
        return result.entities
    
    def predict_with_ac(self, text: str) -> List[MatchResult]:
        if self.ac_matcher is None:
            logger.warning("AC matcher not available")
            return []
        
        return self.ac_matcher.search(text)
    
    def _convert_ac_to_entity(self, match: MatchResult) -> Entity:
        return Entity(
            text=match.entity,
            entity_type=match.entity_type,
            start=match.start_index,
            end=match.end_index,
            score=match.confidence
        )
    
    def _is_overlapping(self, entity1: Entity, entity2: Entity) -> bool:
        return not (entity1.end <= entity2.start or entity1.start >= entity2.end)
    
    def _merge_entities(self,
                        ner_entities: List[Entity],
                        ac_entities: List[Entity]) -> List[CombinedEntity]:
        combined_entities: List[CombinedEntity] = []
        
        for entity in ac_entities:
            combined_entities.append(CombinedEntity(
                text=entity.text,
                entity_type=entity.entity_type,
                start=entity.start,
                end=entity.end,
                source="ac_matcher",
                confidence=entity.score,
                score=entity.score
            ))
        
        for entity in ner_entities:
            overlap = False
            for existing in combined_entities:
                if not (entity.end <= existing.start or entity.start >= existing.end):
                    overlap = True
                    break
            
            if not overlap:
                combined_entities.append(CombinedEntity(
                    text=entity.text,
                    entity_type=entity.entity_type,
                    start=entity.start,
                    end=entity.end,
                    source="ner_model",
                    confidence=entity.score,
                    score=entity.score
                ))
        
        combined_entities.sort(key=lambda x: x.start)
        
        return combined_entities
    
    def predict(self, text: str) -> CombinedPredictionResult:
        if not text or text.strip() == "":
            return CombinedPredictionResult(
                text=text,
                entities=[],
                ac_entities=[],
                ner_entities=[],
                statistics={
                    "total_entities": 0,
                    "ac_entities_count": 0,
                    "ner_entities_count": 0,
                    "merged_entities_count": 0
                }
            )
        
        ac_matches: List[MatchResult] = []
        if self.ac_matcher is not None:
            ac_matches = self.predict_with_ac(text)
        
        ac_entities = [self._convert_ac_to_entity(m) for m in ac_matches]
        ac_entities_dict = [
            {
                "text": m.entity,
                "entity_type": m.entity_type,
                "start": m.start_index,
                "end": m.end_index,
                "confidence": m.confidence
            }
            for m in ac_matches
        ]
        
        ner_entities: List[Entity] = []
        ner_entities_dict: List[Dict[str, Any]] = []
        
        if self.predictor is not None:
            ner_entities = self.predict_with_ner(text)
            ner_entities_dict = [e.to_dict() for e in ner_entities]
        
        merged_entities = self._merge_entities(ner_entities, ac_entities)
        
        statistics = {
            "total_entities": len(merged_entities),
            "ac_entities_count": len(ac_entities),
            "ner_entities_count": len(ner_entities),
            "merged_entities_count": len(merged_entities)
        }
        
        return CombinedPredictionResult(
            text=text,
            entities=merged_entities,
            ac_entities=ac_entities_dict,
            ner_entities=ner_entities_dict,
            statistics=statistics
        )
    
    def predict_batch(self, texts: List[str]) -> List[CombinedPredictionResult]:
        results = []
        for text in texts:
            result = self.predict(text)
            results.append(result)
        return results
    
    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        result = self.predict(text)
        return [e.to_dict() for e in result.entities]
    
    def get_entity_types(self) -> Dict[str, List[str]]:
        entity_types = {}
        
        if self.ac_matcher is not None:
            ac_types = list(self.ac_matcher.get_entity_types())
            entity_types["ac_matcher"] = ac_types
        
        if self.predictor is not None:
            ner_types = self.predictor.get_entity_types()
            entity_types["ner_model"] = ner_types
        
        return entity_types
    
    def add_custom_entities(self, entities: Dict[str, List[str]]):
        if self.ac_matcher is not None:
            self.ac_matcher.add_entities_from_dict(entities)
            self.ac_matcher.build()
            logger.info(f"Added {sum(len(v) for v in entities.values())} custom entities")
    
    def is_initialized(self) -> bool:
        return self._initialized


_pipeline_instance: Optional[NERPipeline] = None


def get_ner_pipeline(model_path: Optional[str] = None,
                      bert_model_name: str = 'bert-base-chinese',
                      use_ac_matcher: bool = True,
                      device: Optional[str] = None) -> NERPipeline:
    global _pipeline_instance
    
    if _pipeline_instance is None:
        _pipeline_instance = NERPipeline(
            model_path=model_path,
            bert_model_name=bert_model_name,
            use_ac_matcher=use_ac_matcher,
            device=device
        )
    
    return _pipeline_instance


def predict_combined_entities(text: str,
                               model_path: str = "./models/ner_model.bin",
                               bert_model_name: str = 'bert-base-chinese',
                               use_ac_matcher: bool = True,
                               device: Optional[str] = None) -> Dict[str, Any]:
    pipeline = get_ner_pipeline(
        model_path=model_path if os.path.exists(model_path) else None,
        bert_model_name=bert_model_name,
        use_ac_matcher=use_ac_matcher,
        device=device
    )
    
    result = pipeline.predict(text)
    return result.to_dict()


def demonstrate_cooperation():
    print("=" * 80)
    print("医疗知识图谱问答系统 - 实体识别协作机制演示")
    print("=" * 80)
    
    print("""
    
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                          实体识别协作机制说明                                   ║
    ╠══════════════════════════════════════════════════════════════════════════════╣
    ║                                                                                  ║
    ║  本系统采用「双重实体识别策略」，结合了两种不同的实体识别方法：                ║
    ║                                                                                  ║
    ║  ┌──────────────────────────────────────────────────────────────────────────┐ ║
    ║  │                      方法一：Aho-Corasick 多模式匹配                        │ ║
    ║  ├──────────────────────────────────────────────────────────────────────────┤ ║
    ║  │                                                                              │ ║
    ║  │  特点：                                                                      │ ║
    ║  │  ✅ 速度极快 - O(n) 时间复杂度，n 为文本长度                              │ ║
    ║  │ ✅ 准确率高 - 精确匹配已知词典中的实体                                     │ ║
    ║  │ ✅ 实时响应 - 适合问答系统的快速响应需求                                   │ ║
    ║  │ ✅ 可扩展性 - 可以随时添加新实体到词典                                    │ ║
    ║  │                                                                              │ ║
    ║  │  适用场景：                                                                  │ ║
    ║  │  • 已知实体的快速匹配                                                       │ ║
    ║  │  • 高频率的实体（如常见疾病、症状、药物）                                  │ ║
    ║  │  • 需要实时响应的问答场景                                                   │ ║
    ║  │                                                                              │ ║
    ║  │  原理：                                                                      │ ║
    ║  │  将所有医疗实体构建为一个 Trie 树，然后通过 BFS 构建失败指针，             │ ║
    ║  │  实现一次遍历文本即可找到所有匹配的实体。                                   │ ║
    ║  │                                                                              │ ║
    ║  └──────────────────────────────────────────────────────────────────────────┘ ║
    ║                                                                                  ║
    ║  ┌──────────────────────────────────────────────────────────────────────────┐ ║
    ║  │                    方法二：BERT+LSTM+CRF 深度学习模型                       │ ║
    ║  ├──────────────────────────────────────────────────────────────────────────┤ ║
    ║  │                                                                              │ ║
    ║  │  特点：                                                                      │ ║
    ║  │  ✅ 泛化能力强 - 可以识别未见过的实体（未登录词）                          │ ║
    ║  │ ✅ 上下文理解 - 基于上下文语义识别实体，而非简单字符串匹配                 │ ║
    ║  │ ✅ 复杂场景 - 可以处理长句、歧义词、缩写等复杂情况                        │ ║
    ║  │ ✅ 边界准确 - CRF 层可以优化实体边界预测                                   │ ║
    ║  │                                                                              │ ║
    ║  │  适用场景：                                                                  │ ║
    ║  │  • 未知实体的识别（未登录词）                                               │ ║
    ║  │  • 需要语义理解的复杂句子                                                   │ ║
    ║  │  • 歧义词、缩写词的处理                                                     │ ║
    ║  │  • 专业术语的识别                                                           │ ║
    ║  │                                                                              │ ║
    ║  │  模型结构：                                                                  │ ║
    ║  │                                                                              │ ║
    ║  │  ┌─────────┐    ┌────────┐    ┌─────────┐    ┌─────────┐               │ ║
    ║  │  │  输入   │───▶│  BERT  │───▶│  LSTM   │───▶│  CRF    │───▶ 输出标签   │ ║
    ║  │  │ 文本   │    │ 编码器 │    │  序列   │    │  层     │               │ ║
    ║  │  └─────────┘    └────────┘    └─────────┘    └─────────┘               │ ║
    ║  │                                                                              │ ║
    ║  │  BERT: 提取上下文语义特征                                                   │ ║
    ║  │  LSTM: 捕获序列依赖关系                                                     │ ║
    ║  │  CRF: 优化标签序列，考虑标签间的依赖                                       │ ║
    ║  │                                                                              │ ║
    ║  └──────────────────────────────────────────────────────────────────────────┘ ║
    ║                                                                                  ║
    ║  ┌──────────────────────────────────────────────────────────────────────────┐ ║
    ║  │                         协作策略：优势互补                                    │ ║
    ║  ├──────────────────────────────────────────────────────────────────────────┤ ║
    ║  │                                                                              │ ║
    ║  │  两种方法各有优势，通过以下策略实现协作：                                    │ ║
    ║  │                                                                              │ ║
    ║  │  1. 并行执行                                                                 │ ║
    ║  │     ┌─────────────┐                                                         │ ║
    ║  │     │   用户输入   │                                                         │ ║
    ║  │     └──────┬──────┘                                                         │ ║
    ║  │            │                                                                 │ ║
    ║  │     ┌──────┴──────┐                                                         │ ║
    ║  │     │             │                                                         │ ║
    ║  │  ┌──▼──┐       ┌──▼──┐                                                      │ ║
    ║  │  │ AC  │       │BERT │                                                      │ ║
    ║  │  │匹配 │       │+LSTM │                                                      │ ║
    ║  │  │     │       │+CRF  │                                                      │ ║
    ║  │  └──┬──┘       └──┬──┘                                                      │ ║
    ║  │     │             │                                                         │ ║
    ║  │     └──────┬──────┘                                                         │ ║
    ║  │            │                                                                 │ ║
    ║  │     ┌──────▼──────┐                                                         │ ║
    ║  │     │  合并去重   │                                                         │ ║
    ║  │     │  输出最终   │                                                         │ ║
    ║  │     │  实体列表   │                                                         │ ║
    ║  │     └─────────────┘                                                         │ ║
    ║  │                                                                              │ ║
    ║  │  2. 合并策略                                                                 │ ║
    ║  │     • AC 匹配结果优先（准确率高）                                           │ ║
    ║  │     • NER 模型结果补充（泛化能力强）                                        │ ║
    ║  │     • 去重：去除重叠的实体                                                  │ ║
    ║  │     • 排序：按在文本中的位置排序                                            │ ║
    ║  │                                                                              │ ║
    ║  │  3. 优势互补                                                                 │ ║
    ║  │     ┌──────────────────────────────────────────────────────────────────┐  │ ║
    ║  │     │              AC 自动机          │         BERT+LSTM+CRF           │  │ ║
    ║  │     ├──────────────────────────────────────────────────────────────────┤  │ ║
    ║  │     │  已知实体    │    ✅ 精确匹配     │  未知实体    │    ✅ 可识别   │  │ ║
    ║  │     │  匹配速度    │    ✅ O(n) 极快   │  上下文理解  │    ✅ 支持     │  │ ║
    ║  │     │  实时响应    │    ✅ 支持         │  复杂场景    │    ✅ 支持     │  │ ║
    ║  │     │  准确率      │    ✅ 高           │  边界预测    │    ✅ 优化     │  │ ║
    ║  │     │  可扩展性    │    ✅ 好           │  泛化能力    │    ✅ 强       │  │ ║
    ║  │     └──────────────────────────────────────────────────────────────────┘  │ ║
    ║  │                                                                              │ ║
    ║  └──────────────────────────────────────────────────────────────────────────┘ ║
    ║                                                                                  ║
    ║  ┌──────────────────────────────────────────────────────────────────────────┐ ║
    ║  │                           实际应用示例                                        │ ║
    ║  ├──────────────────────────────────────────────────────────────────────────┤ ║
    ║  │                                                                              │ ║
    ║  │  示例 1：已知实体的快速匹配                                                 │ ║
    ║  │  输入：「我最近头痛而且失眠怎么办」                                         │ ║
    ║  │                                                                              │ ║
    ║  │  AC 自动机匹配结果：                                                        │ ║
    ║  │  • 头痛 (症状) - 精确匹配                                                   │ ║
    ║  │  • 失眠 (症状) - 精确匹配                                                   │ ║
    ║  │                                                                              │ ║
    ║  │  结果：立即返回，用户获得快速响应                                           │ ║
    ║  │                                                                              │ ║
    ║  │  ────────────────────────────────────────────────────────────────────────  │ ║
    ║  │                                                                              │ ║
    ║  │  示例 2：未知实体的识别（假设模型已训练）                                   │ ║
    ║  │  输入：「患者出现间歇性跛行伴下肢麻木症状」                                  │ ║
    ║  │                                                                              │ ║
    ║  │  AC 自动机匹配结果：                                                        │ ║
    ║  │  • 间歇性 (可能不匹配)                                                      │ ║
    ║  │  • 跛行 (可能不匹配)                                                        │ ║
    ║  │  • 下肢 (身体部位)                                                          │ ║
    ║  │  • 麻木 (症状)                                                              │ ║
    ║  │  • 症状 (可能匹配)                                                          │ ║
    ║  │                                                                              │ ║
    ║  │  BERT+LSTM+CRF 模型识别结果：                                               │ ║
    ║  │  • 间歇性跛行 (症状) - 基于上下文语义识别                                   │ ║
    ║  │  • 下肢麻木 (症状) - 优化边界预测                                           │ ║
    ║  │                                                                              │ ║
    ║  │  结果：补充识别了 AC 自动机未能识别的专业术语                               │ ║
    ║  │                                                                              │ ║
    ║  │  ────────────────────────────────────────────────────────────────────────  │ ║
    ║  │                                                                              │ ║
    ║  │  示例 3：歧义处理                                                            │ ║
    ║  │  输入：「患者需要做心脏搭桥，术后要服用阿司匹林」                            │ ║
    ║  │                                                                              │ ║
    ║  │  AC 自动机匹配结果：                                                        │ ║
    ║  │  • 心脏 (身体部位)                                                          │ ║
    ║  │  • 搭桥 (可能不匹配)                                                        │ ║
    ║  │  • 手术 (可能不匹配)                                                        │ ║
    ║  │  • 阿司匹林 (药物) - 精确匹配                                               │ ║
    ║  │                                                                              │ ║
    ║  │  BERT+LSTM+CRF 模型识别结果：                                               │ ║
    ║  │  • 心脏搭桥 (手术) - 基于上下文理解为手术名称                              │ ║
    ║  │  • 阿司匹林 (药物) - 确认                                                  │ ║
    ║  │                                                                              │ ║
    ║  │  结果：正确理解「心脏搭桥」是手术而非简单词汇组合                          │ ║
    ║  │                                                                              │ ║
    ║  └──────────────────────────────────────────────────────────────────────────┘ ║
    ║                                                                                  ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    
    """)
    
    print("\n" + "=" * 80)
    print("实际演示测试")
    print("=" * 80)
    
    test_cases = [
        {
            "text": "我最近头痛而且失眠怎么办",
            "description": "示例 1：常见症状的快速匹配",
            "expectation": "AC 自动机应该能快速匹配「头痛」和「失眠」"
        },
        {
            "text": "高血压患者需要长期服用硝苯地平，定期监测血压",
            "description": "示例 2：疾病、药物、症状的组合",
            "expectation": "AC 自动机应该能匹配「高血压」「硝苯地平」「血压」"
        },
        {
            "text": "糖尿病患者应注意控制血糖，按时注射胰岛素",
            "description": "示例 3：糖尿病相关术语",
            "expectation": "AC 自动机应该能匹配「糖尿病」「血糖」「胰岛素」"
        },
        {
            "text": "胃镜检查显示有胃炎，医生开了奥美拉唑",
            "description": "示例 4：检查、疾病、药物的组合",
            "expectation": "AC 自动机应该能匹配「胃镜」「胃炎」「奥美拉唑」"
        },
        {
            "text": "胸部CT检查发现肺部阴影，建议进一步检查",
            "description": "示例 5：检查和症状描述",
            "expectation": "AC 自动机应该能匹配「胸部CT」「CT」「检查」"
        },
        {
            "text": "心电图检查显示心肌缺血，可能是冠心病",
            "description": "示例 6：心脏相关术语",
            "expectation": "AC 自动机应该能匹配「心电图」「心肌缺血」「冠心病」"
        },
        {
            "text": "患者出现腹痛、腹胀、恶心、呕吐等症状",
            "description": "示例 7：多种症状的组合",
            "expectation": "AC 自动机应该能匹配「腹痛」「腹胀」「恶心」「呕吐」「症状」"
        },
        {
            "text": "患者出现发热、咳嗽、咳痰等症状，可能是感冒",
            "description": "示例 8：感冒症状",
            "expectation": "AC 自动机应该能匹配「发热」「咳嗽」「咳痰」「症状」「感冒」"
        }
    ]
    
    print("\n初始化 NER Pipeline...")
    pipeline = NERPipeline(
        model_path=None,
        use_ac_matcher=True
    )
    
    print(f"\nPipeline 状态:")
    print(f"  - AC Matcher 可用: {pipeline.ac_matcher is not None}")
    print(f"  - NER Model 可用: {pipeline.predictor is not None}")
    
    if pipeline.ac_matcher:
        print(f"  - AC Matcher 实体数: {pipeline.ac_matcher.size()}")
        print(f"  - AC Matcher 实体类型: {', '.join(pipeline.ac_matcher.get_entity_types())}")
    
    print("\n" + "=" * 80)
    print("运行测试用例")
    print("=" * 80)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'─' * 80}")
        print(f"测试用例 {i}: {test_case['description']}")
        print(f"{'─' * 80}")
        print(f"\n输入文本: {test_case['text']}")
        print(f"预期: {test_case['expectation']}")
        
        result = pipeline.predict(test_case['text'])
        
        print(f"\n识别结果:")
        print(f"  总实体数: {result.statistics['total_entities']}")
        print(f"  AC 匹配数: {result.statistics['ac_entities_count']}")
        print(f"  NER 识别数: {result.statistics['ner_entities_count']}")
        
        if result.entities:
            print(f"\n  识别到的实体:")
            for entity in result.entities:
                source_icon = "🔍" if entity.source == "ac_matcher" else "🧠"
                print(f"    {source_icon} '{entity.text}' ({entity.entity_type}) "
                      f"位置: [{entity.start}, {entity.end}]")
                print(f"       来源: {entity.source}")
        else:
            print(f"\n  未识别到实体 (注意: NER 模型使用随机权重)")
        
        print(f"\n  AC Matcher 详细结果:")
        if result.ac_entities:
            for entity in result.ac_entities:
                print(f"    🔍 '{entity['text']}' ({entity['entity_type']})")
        else:
            print(f"    无 (AC Matcher 未找到匹配)")
        
        print(f"\n  NER Model 详细结果:")
        if result.ner_entities:
            for entity in result.ner_entities:
                print(f"    🧠 '{entity['text']}' ({entity['entity_type']})")
        else:
            print(f"    无 (NER Model 使用随机权重，可能不准确)")
    
    print("\n" + "=" * 80)
    print("演示总结")
    print("=" * 80)
    
    print("""
    
    本系统实现了「双重实体识别策略」，通过两种方法的协作实现优势互补：
    
    1. Aho-Corasick 多模式匹配
       • 速度极快，适合实时问答
       • 准确率高，精确匹配已知实体
       • 可扩展性好，随时添加新词
    
    2. BERT+LSTM+CRF 深度学习模型
       • 泛化能力强，可识别未登录词
       • 上下文理解，处理复杂语义
       • CRF 优化，边界预测更准确
    
    协作策略：
    • 两种方法并行执行
    • AC 匹配结果优先（准确率高）
    • NER 结果补充（泛化能力强）
    • 合并去重，按位置排序
    
    这种双重策略既保证了系统的实时响应能力，
    又提供了对复杂场景和未知实体的处理能力。
    
    """)


if __name__ == "__main__":
    demonstrate_cooperation()
