import os
import sys
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

try:
    from transformers import BertTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from models.bert_lstm_crf import MedicalNERModel, BERT_LSTM_CRF, BERT_CRF
from utils.label_utils import (
    LabelConverter, EntityExtractor, DataProcessor,
    Entity, get_default_label_converter, get_default_entity_extractor
)


@dataclass
class PredictionResult:
    text: str
    entities: List[Entity]
    tokens: List[str]
    labels: List[str]
    scores: List[float]
    confidence: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "entities": [e.to_dict() for e in self.entities],
            "tokens": self.tokens,
            "labels": self.labels,
            "scores": self.scores,
            "confidence": self.confidence
        }
    
    def get_entities_by_type(self, entity_type: str) -> List[Entity]:
        return [e for e in self.entities if e.entity_type == entity_type]
    
    def get_unique_entities(self) -> List[str]:
        return list(set(e.text for e in self.entities))
    
    def get_entity_texts(self) -> List[str]:
        return [e.text for e in self.entities]


class MedicalNERPredictor:
    def __init__(self,
                 model_path: Optional[str] = None,
                 bert_model_name: str = 'bert-base-chinese',
                 num_tags: int = 65,
                 hidden_dim: int = 256,
                 num_lstm_layers: int = 2,
                 lstm_dropout: float = 0.1,
                 bert_dropout: float = 0.1,
                 use_lstm: bool = True,
                 use_crf: bool = True,
                 label_schema: str = "BIO",
                 device: Optional[str] = None):
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required for MedicalNERPredictor")
        
        self.bert_model_name = bert_model_name
        self.num_tags = num_tags
        self.hidden_dim = hidden_dim
        self.num_lstm_layers = num_lstm_layers
        self.lstm_dropout = lstm_dropout
        self.bert_dropout = bert_dropout
        self.use_lstm = use_lstm
        self.use_crf = use_crf
        self.label_schema = label_schema
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.label_converter = LabelConverter(label_schema)
        self.entity_extractor = EntityExtractor(label_schema)
        self.data_processor = DataProcessor(label_schema)
        
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        
        self.model = self._build_model()
        self.model.to(self.device)
        self.model.eval()
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        
        self._model_loaded = model_path is not None and os.path.exists(model_path)
    
    def _build_model(self) -> torch.nn.Module:
        try:
            model = MedicalNERModel(
                bert_model_name=self.bert_model_name,
                num_tags=self.num_tags,
                hidden_dim=self.hidden_dim,
                num_lstm_layers=self.num_lstm_layers,
                lstm_dropout=self.lstm_dropout,
                bert_dropout=self.bert_dropout,
                freeze_bert=False,
                use_lstm=self.use_lstm,
                use_crf=self.use_crf
            )
        except Exception as e:
            print(f"Warning: Could not create MedicalNERModel: {e}")
            print("Creating simplified model...")
            model = BERT_CRF(
                bert_model_name=self.bert_model_name,
                num_tags=self.num_tags,
                bert_dropout=self.bert_dropout,
                freeze_bert=False
            )
        
        return model
    
    def load_model(self, model_path: str) -> bool:
        try:
            print(f"Loading model from {model_path}...")
            
            state_dict = torch.load(model_path, map_location=self.device)
            
            model_state_dict = self.model.state_dict()
            
            new_state_dict = {}
            for key, value in state_dict.items():
                if key in model_state_dict:
                    if model_state_dict[key].shape == value.shape:
                        new_state_dict[key] = value
                    else:
                        print(f"Warning: Shape mismatch for {key}: "
                              f"expected {model_state_dict[key].shape}, got {value.shape}")
                else:
                    print(f"Warning: Key {key} not found in model state dict")
            
            model_state_dict.update(new_state_dict)
            self.model.load_state_dict(model_state_dict, strict=False)
            
            self.model.eval()
            self._model_loaded = True
            print(f"Model loaded successfully from {model_path}")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _preprocess_text(self, text: str, max_length: int = 128) -> Dict[str, torch.Tensor]:
        tokens = list(text)
        
        tokenized = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': tokenized['input_ids'].to(self.device),
            'attention_mask': tokenized['attention_mask'].to(self.device),
            'token_type_ids': tokenized.get('token_type_ids', 
                                             torch.zeros_like(tokenized['input_ids'])).to(self.device)
        }
    
    def _predict_labels(self, 
                        input_ids: torch.Tensor,
                        attention_mask: torch.Tensor,
                        token_type_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            if hasattr(self.model, 'predict'):
                best_score, best_tags = self.model.predict(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
            else:
                emissions, _ = self.model(
                    input_ids=input_ids,
                    tags=None,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
                
                best_tags = torch.argmax(emissions, dim=-1)
                best_score = torch.zeros(input_ids.size(0), device=self.device)
        
        return best_score, best_tags
    
    def _postprocess(self,
                     text: str,
                     best_tags: torch.Tensor,
                     attention_mask: torch.Tensor,
                     best_score: torch.Tensor) -> PredictionResult:
        batch_size = best_tags.size(0)
        if batch_size == 0:
            return PredictionResult(
                text=text,
                entities=[],
                tokens=[],
                labels=[],
                scores=[],
                confidence=0.0
            )
        
        tags_list = best_tags[0].cpu().numpy().tolist()
        mask_list = attention_mask[0].cpu().numpy().tolist()
        
        tokens = list(text)
        actual_length = min(len(tokens), sum(mask_list) - 2)
        
        actual_tags = tags_list[1:actual_length + 1] if len(tags_list) > 2 else []
        
        labels = self.label_converter.convert_to_labels(actual_tags)
        
        while len(labels) < len(tokens):
            labels.append("O")
        
        labels = labels[:len(tokens)]
        
        entities = self.entity_extractor.extract_entities(tokens, labels)
        
        for entity in entities:
            entity.text = text[entity.start:entity.end]
        
        confidence = float(best_score[0].cpu().item()) if best_score.numel() > 0 else 1.0
        
        scores = [1.0] * len(tokens)
        
        return PredictionResult(
            text=text,
            entities=entities,
            tokens=tokens,
            labels=labels,
            scores=scores,
            confidence=confidence
        )
    
    def predict(self, text: str, max_length: int = 128) -> PredictionResult:
        if not text or text.strip() == "":
            return PredictionResult(
                text=text,
                entities=[],
                tokens=[],
                labels=[],
                scores=[],
                confidence=0.0
            )
        
        inputs = self._preprocess_text(text, max_length)
        
        best_score, best_tags = self._predict_labels(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            token_type_ids=inputs.get('token_type_ids')
        )
        
        result = self._postprocess(
            text=text,
            best_tags=best_tags,
            attention_mask=inputs['attention_mask'],
            best_score=best_score
        )
        
        return result
    
    def predict_batch(self, texts: List[str], max_length: int = 128) -> List[PredictionResult]:
        results = []
        for text in texts:
            result = self.predict(text, max_length)
            results.append(result)
        return results
    
    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        result = self.predict(text)
        return [e.to_dict() for e in result.entities]
    
    def get_entity_types(self) -> List[str]:
        return self.label_converter.get_entity_types()
    
    def is_model_loaded(self) -> bool:
        return self._model_loaded


_predictor_instance: Optional[MedicalNERPredictor] = None


def get_predictor(model_path: Optional[str] = None,
                   bert_model_name: str = 'bert-base-chinese',
                   device: Optional[str] = None) -> MedicalNERPredictor:
    global _predictor_instance
    
    if _predictor_instance is None:
        _predictor_instance = MedicalNERPredictor(
            model_path=model_path,
            bert_model_name=bert_model_name,
            device=device
        )
    
    return _predictor_instance


def predict_medical_entity(text: str,
                            model_path: str = "./models/ner_model.bin",
                            bert_model_name: str = 'bert-base-chinese',
                            device: Optional[str] = None) -> List[Dict[str, Any]]:
    if not TRANSFORMERS_AVAILABLE:
        print("Warning: transformers library not available. "
              "Returning empty entity list.")
        return []
    
    predictor = get_predictor(
        model_path=model_path if os.path.exists(model_path) else None,
        bert_model_name=bert_model_name,
        device=device
    )
    
    if not predictor.is_model_loaded():
        print(f"Warning: Model not loaded from {model_path}. "
              f"Model will use random weights for demonstration.")
        print("For production use, please train the model first.")
    
    result = predictor.predict(text)
    
    if not result.entities:
        print(f"No entities extracted from text: '{text}'")
        print("This may be because:")
        print("  1. Model weights are not loaded (random initialization)")
        print("  2. The text does not contain medical entities")
        print("  3. The model needs to be trained on medical NER data")
    
    return result.to_dict()['entities']


def predict_medical_entities(texts: List[str],
                              model_path: str = "./models/ner_model.bin",
                              bert_model_name: str = 'bert-base-chinese',
                              device: Optional[str] = None) -> List[List[Dict[str, Any]]]:
    if not TRANSFORMERS_AVAILABLE:
        print("Warning: transformers library not available. "
              "Returning empty entity lists.")
        return [[] for _ in texts]
    
    predictor = get_predictor(
        model_path=model_path if os.path.exists(model_path) else None,
        bert_model_name=bert_model_name,
        device=device
    )
    
    results = predictor.predict_batch(texts)
    
    return [r.to_dict()['entities'] for r in results]


def demo_predictor():
    print("=" * 70)
    print("Medical NER Predictor Demo")
    print("=" * 70)
    
    if not TRANSFORMERS_AVAILABLE:
        print("\nError: transformers library is not installed.")
        print("Please install it with: pip install transformers")
        return
    
    print("\n" + "-" * 70)
    print("Note: This demo uses a model with random weights.")
    print("For actual entity extraction, you need to:")
    print("  1. Train the model on medical NER data")
    print("  2. Or load pre-trained weights from ./models/ner_model.bin")
    print("-" * 70)
    
    test_texts = [
        "我最近头痛而且失眠怎么办",
        "患者出现发热、咳嗽、咳痰等症状，可能是感冒",
        "高血压患者需要长期服用硝苯地平，定期监测血压",
        "糖尿病患者应注意控制血糖，按时注射胰岛素",
        "胃镜检查显示有胃炎，医生开了奥美拉唑",
        "胸部CT检查发现肺部阴影，建议进一步检查",
        "心电图检查显示心肌缺血，可能是冠心病",
        "患者出现腹痛、腹胀、恶心、呕吐等症状"
    ]
    
    print("\nCreating predictor...")
    predictor = MedicalNERPredictor(
        model_path=None,
        bert_model_name='bert-base-chinese',
        num_tags=65,
        use_lstm=True,
        use_crf=True
    )
    
    print(f"\nPredictor created successfully!")
    print(f"  - Model loaded: {predictor.is_model_loaded()}")
    print(f"  - Device: {predictor.device}")
    print(f"  - Entity types: {', '.join(predictor.get_entity_types())}")
    
    print("\n" + "=" * 70)
    print("Testing Predictions")
    print("=" * 70)
    
    for text in test_texts:
        print(f"\n原文: {text}")
        print("-" * 70)
        
        result = predictor.predict(text)
        
        if result.entities:
            print(f"  抽取到 {len(result.entities)} 个实体:")
            for entity in result.entities:
                print(f"    - {entity.text} ({entity.entity_type}) "
                      f"位置: [{entity.start}, {entity.end}]")
        else:
            print("  未抽取到实体 (模型使用随机权重)")
        
        if result.labels:
            print(f"\n  标注序列:")
            tokens_str = " ".join([f"{t:4}" for t in result.tokens[:20]])
            labels_str = " ".join([f"{l:4}" for l in result.labels[:20]])
            print(f"    Tokens: {tokens_str}...")
            print(f"    Labels: {labels_str}...")
    
    print("\n" + "=" * 70)
    print("Demo Completed!")
    print("=" * 70)
    print("\nNote:")
    print("  1. This demo uses random weights. Entities may not be accurate.")
    print("  2. For production use, train the model on medical NER data.")
    print("  3. Combine with AC automaton for better entity matching.")


if __name__ == "__main__":
    demo_predictor()
