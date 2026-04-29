import json
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import sys

sys.path.insert(0, os.path.dirname(__file__))

from segmentation.medical_dictionary import MedicalDictionary
from segmentation.greedy_segmentation import GreedySegmentation
from entity_relation.entity_relation_definition import (
    Entity, Relation, Triple,
    EntityType, RelationType,
    get_all_entity_types, get_all_relation_types
)
from entity_relation.relation_extractor import (
    RelationExtractor, EntityFactory, load_cleaned_data
)


@dataclass
class NLPResult:
    original_text: str
    segmented_words: List[str]
    medical_entities: List[tuple]
    extracted_triples: List[Dict[str, Any]]
    statistics: Dict[str, Any]


class NLPPipeline:
    def __init__(self):
        self.medical_dictionary = MedicalDictionary()
        self.segmenter = GreedySegmentation(self.medical_dictionary)
        self.relation_extractor = RelationExtractor()
    
    def process_text(self, text: str, method: str = 'bidirectional') -> NLPResult:
        segmented_words = self.segmenter.segment_text(text, method)
        medical_entities = self.segmenter.extract_medical_entities(text, method)
        
        result = NLPResult(
            original_text=text,
            segmented_words=segmented_words,
            medical_entities=medical_entities,
            extracted_triples=[],
            statistics={
                "total_words": len(segmented_words),
                "medical_entities_count": len(medical_entities),
                "segmentation_method": method
            }
        )
        
        return result
    
    def process_medical_data(self, medical_data_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.relation_extractor.clear()
        triples = self.relation_extractor.extract_from_medical_data(medical_data_list)
        
        entities = self.relation_extractor.get_all_entities()
        statistics = self.relation_extractor.get_statistics()
        
        triples_dict = [t.to_dict() for t in triples]
        entities_dict = [e.to_dict() for e in entities]
        
        return {
            "entities": entities_dict,
            "triples": triples_dict,
            "statistics": statistics
        }
    
    def segment_with_comparison(self, text: str) -> Dict[str, Any]:
        methods = ['forward', 'backward', 'bidirectional']
        method_names = {
            'forward': '正向最大匹配',
            'backward': '逆向最大匹配',
            'bidirectional': '双向最大匹配'
        }
        
        results = {}
        for method in methods:
            words = self.segmenter.segment_text(text, method)
            entities = self.segmenter.extract_medical_entities(text, method)
            results[method] = {
                "name": method_names[method],
                "words": words,
                "entities": entities,
                "word_count": len(words),
                "entity_count": len(entities)
            }
        
        return {
            "original_text": text,
            "comparison": results
        }
    
    def add_custom_words(self, words: List[str], category: str = "其他"):
        self.medical_dictionary.add_words(words, category)
        self.segmenter = GreedySegmentation(self.medical_dictionary)
    
    def get_entity_types(self) -> List[Dict[str, Any]]:
        return get_all_entity_types()
    
    def get_relation_types(self) -> List[Dict[str, Any]]:
        return get_all_relation_types()
    
    def save_results(self, results: Dict[str, Any], output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"结果已保存到: {output_path}")
    
    def save_to_neo4j_cypher(self, output_path: str):
        self.relation_extractor.save_to_neo4j_format(output_path)
    
    def get_dictionary_info(self) -> Dict[str, Any]:
        return {
            "total_words": len(self.medical_dictionary),
            "max_word_length": self.medical_dictionary.get_max_word_length(),
            "categories": self._get_category_distribution()
        }
    
    def _get_category_distribution(self) -> Dict[str, int]:
        categories = {}
        for word in self.medical_dictionary.get_all_words():
            category = self.medical_dictionary.get_category(word)
            if category not in categories:
                categories[category] = 0
            categories[category] += 1
        return categories


def run_demo():
    print("=" * 70)
    print("医疗知识图谱 NLP 处理管道演示")
    print("=" * 70)
    
    pipeline = NLPPipeline()
    
    print("\n" + "=" * 70)
    print("1. 医疗词典信息")
    print("=" * 70)
    dict_info = pipeline.get_dictionary_info()
    print(f"总词汇数: {dict_info['total_words']}")
    print(f"最大词长: {dict_info['max_word_length']}")
    print(f"类别分布:")
    for category, count in dict_info['categories'].items():
        print(f"  - {category}: {count}")
    
    print("\n" + "=" * 70)
    print("2. 分词功能演示")
    print("=" * 70)
    
    test_texts = [
        "患者出现发热、头痛、咳嗽等症状，医生诊断为感冒，开了阿司匹林和布洛芬。",
        "高血压患者需要长期服用硝苯地平，定期监测血压，控制饮食。",
        "糖尿病患者应注意控制血糖，按时注射胰岛素，避免并发症。"
    ]
    
    for text in test_texts:
        print(f"\n原文: {text}")
        print("-" * 70)
        
        comparison = pipeline.segment_with_comparison(text)
        for method, result in comparison['comparison'].items():
            print(f"{result['name']}: {' / '.join(result['words'])}")
        
        print("\n医疗实体:")
        bidirectional_result = comparison['comparison']['bidirectional']
        for entity, category in bidirectional_result['entities']:
            print(f"  - {entity}: {category}")
    
    print("\n" + "=" * 70)
    print("3. 实体类型和关系类型定义")
    print("=" * 70)
    
    print("\n实体类型:")
    entity_types = pipeline.get_entity_types()
    for et in entity_types[:8]:
        print(f"  - {et['type']} ({et['chinese_alias']}): {et['description']}")
    if len(entity_types) > 8:
        print(f"  ... 还有 {len(entity_types) - 8} 种实体类型")
    
    print("\n关系类型:")
    relation_types = pipeline.get_relation_types()
    for rt in relation_types[:8]:
        print(f"  - {rt['type']} ({rt['chinese_alias']}): {rt['description']}")
    if len(relation_types) > 8:
        print(f"  ... 还有 {len(relation_types) - 8} 种关系类型")
    
    print("\n" + "=" * 70)
    print("4. 关系抽取演示（从结构化医疗数据）")
    print("=" * 70)
    
    sample_medical_data = [
        {
            "disease_id": "DIS_001",
            "disease_name": "感冒",
            "alias": ["上呼吸道感染"],
            "department": ["内科", "呼吸内科"],
            "symptoms": ["鼻塞", "流涕", "咳嗽", "咽痛", "发热"],
            "causes": ["病毒感染", "受凉", "过度劳累"],
            "treatment_methods": ["休息", "多喝水", "对症治疗"],
            "medications": ["布洛芬", "对乙酰氨基酚", "伪麻黄碱"],
            "prevention_methods": ["加强锻炼", "注意保暖", "避免接触感染者"],
            "diagnosis_methods": ["临床表现", "血常规检查"],
            "risk_factors": ["老年人", "儿童", "免疫力低下者"],
            "complications": ["肺炎", "鼻窦炎", "中耳炎"],
            "source": "医学知识库"
        },
        {
            "disease_id": "DIS_002",
            "disease_name": "高血压",
            "alias": ["原发性高血压"],
            "department": ["内科", "心血管内科"],
            "symptoms": ["头晕", "头痛", "心悸", "耳鸣"],
            "causes": ["遗传因素", "高盐饮食", "肥胖", "缺乏运动"],
            "treatment_methods": ["生活方式干预", "药物治疗", "定期监测血压"],
            "medications": ["硝苯地平", "氨氯地平", "缬沙坦"],
            "prevention_methods": ["低盐饮食", "控制体重", "适量运动"],
            "diagnosis_methods": ["血压测量", "动态血压监测"],
            "risk_factors": ["家族史", "肥胖", "高盐饮食", "吸烟"],
            "complications": ["脑出血", "脑梗死", "心肌梗死"],
            "source": "医学知识库"
        }
    ]
    
    extraction_results = pipeline.process_medical_data(sample_medical_data)
    
    print("\n统计信息:")
    stats = extraction_results['statistics']
    print(f"  实体总数: {stats['total_entities']}")
    print(f"  三元组总数: {stats['total_triples']}")
    
    print("\n实体类型分布:")
    for entity_type, count in stats['entity_type_counts'].items():
        print(f"  - {entity_type}: {count}")
    
    print("\n关系类型分布:")
    for rel_type, count in stats['relation_type_counts'].items():
        print(f"  - {rel_type}: {count}")
    
    print("\n示例三元组:")
    for triple_dict in extraction_results['triples'][:15]:
        subject_name = triple_dict['subject']['name']
        predicate = triple_dict['predicate']
        object_name = triple_dict['object']['name']
        print(f"  {subject_name} --[{predicate}]--> {object_name}")
    
    print("\n" + "=" * 70)
    print("5. 示例 Neo4j Cypher 语句")
    print("=" * 70)
    
    base_dir = os.path.dirname(__file__)
    output_dir = os.path.join(base_dir, '..', 'data')
    os.makedirs(output_dir, exist_ok=True)
    
    cypher_path = os.path.join(output_dir, 'import_to_neo4j.cypher')
    pipeline.save_to_neo4j_cypher(cypher_path)
    
    print(f"\nCypher 语句已保存到: {cypher_path}")
    
    print("\n" + "=" * 70)
    print("演示完成！")
    print("=" * 70)


def process_real_data():
    print("\n" + "=" * 70)
    print("处理实际医疗数据")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.dirname(__file__))
    cleaned_data_path = os.path.join(base_dir, 'data', 'cleaned_medical_data.json')
    
    if not os.path.exists(cleaned_data_path):
        print(f"警告: 数据文件不存在: {cleaned_data_path}")
        print("请先运行数据清洗脚本生成数据。")
        return
    
    print(f"加载数据: {cleaned_data_path}")
    medical_data = load_cleaned_data(cleaned_data_path)
    print(f"成功加载 {len(medical_data)} 条数据")
    
    pipeline = NLPPipeline()
    results = pipeline.process_medical_data(medical_data)
    
    output_dir = os.path.join(base_dir, 'data')
    os.makedirs(output_dir, exist_ok=True)
    
    json_path = os.path.join(output_dir, 'knowledge_graph.json')
    pipeline.save_results(results, json_path)
    
    cypher_path = os.path.join(output_dir, 'knowledge_graph.cypher')
    pipeline.save_to_neo4j_cypher(cypher_path)
    
    print("\n" + "=" * 70)
    print("处理完成！")
    print("=" * 70)
    
    stats = results['statistics']
    print(f"\n统计信息:")
    print(f"  实体总数: {stats['total_entities']}")
    print(f"  三元组总数: {stats['total_triples']}")
    
    print(f"\n输出文件:")
    print(f"  - JSON格式: {json_path}")
    print(f"  - Cypher格式: {cypher_path}")


if __name__ == "__main__":
    run_demo()
