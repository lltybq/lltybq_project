import json
import re
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import pandas as pd


@dataclass
class CleanedMedicalData:
    disease_id: str
    disease_name: str
    alias: List[str]
    department: List[str]
    symptoms: List[str]
    causes: List[str]
    treatment_methods: List[str]
    medications: List[str]
    prevention_methods: List[str]
    diagnosis_methods: List[str]
    risk_factors: List[str]
    complications: List[str]
    source: str


class DataCleaner:
    def __init__(self):
        self.html_tag_pattern = re.compile(r'<[^>]+>')
        self.whitespace_pattern = re.compile(r'\s+')
        self.special_chars_pattern = re.compile(r'[^\u4e00-\u9fa5a-zA-Z0-9\s、，,。.；;：:""''（）()【】\[\]]')
        
    def remove_html_tags(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return ""
        return self.html_tag_pattern.sub('', text)
    
    def clean_text(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return ""
        
        text = self.remove_html_tags(text)
        text = self.whitespace_pattern.sub(' ', text)
        text = text.strip()
        
        return text
    
    def split_list(self, text: str, separators: List[str] = None) -> List[str]:
        if not text:
            return []
        
        if separators is None:
            separators = ['、', '，', ',', '；', ';', '\n', '。', '.']
        
        pattern = '|'.join(map(re.escape, separators))
        items = re.split(pattern, text)
        items = [self.clean_text(item) for item in items]
        items = [item for item in items if item and len(item) > 0]
        
        items = self.remove_duplicates(items)
        
        return items
    
    def remove_duplicates(self, items: List[str]) -> List[str]:
        seen = set()
        result = []
        for item in items:
            normalized = item.lower().strip()
            if normalized not in seen and normalized:
                seen.add(normalized)
                result.append(item)
        return result
    
    def generate_disease_id(self, disease_name: str, index: int) -> str:
        normalized_name = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', disease_name)
        return f"D{index:04d}_{normalized_name[:10]}"
    
    def normalize_department(self, department: str) -> List[str]:
        if not department:
            return []
        
        dept_map = {
            '内科': ['内科'],
            '呼吸内科': ['内科', '呼吸内科'],
            '心血管内科': ['内科', '心血管内科'],
            '消化内科': ['内科', '消化内科'],
            '内分泌科': ['内科', '内分泌科'],
            '神经内科': ['内科', '神经内科'],
            '肾内科': ['内科', '肾内科'],
            '风湿免疫科': ['内科', '风湿免疫科'],
            '外科': ['外科'],
            '骨科': ['外科', '骨科'],
            '普外科': ['外科', '普外科'],
            '神经外科': ['外科', '神经外科'],
            '心胸外科': ['外科', '心胸外科'],
            '泌尿外科': ['外科', '泌尿外科'],
            '妇产科': ['妇产科'],
            '儿科': ['儿科'],
            '眼科': ['眼科'],
            '耳鼻喉科': ['耳鼻喉科'],
            '口腔科': ['口腔科'],
            '皮肤科': ['皮肤科'],
            '精神科': ['精神科'],
            '心理科': ['精神科', '心理科'],
            '肿瘤科': ['肿瘤科'],
            '急诊科': ['急诊科'],
            '中医科': ['中医科'],
            '针灸科': ['中医科', '针灸科'],
            '康复科': ['康复科'],
            '麻醉科': ['麻醉科'],
            '放射科': ['放射科'],
            '检验科': ['检验科'],
            '超声科': ['超声科'],
            '病理科': ['病理科'],
        }
        
        departments = self.split_list(department)
        normalized = []
        
        for dept in departments:
            dept_clean = dept.strip()
            if dept_clean in dept_map:
                for mapped_dept in dept_map[dept_clean]:
                    if mapped_dept not in normalized:
                        normalized.append(mapped_dept)
            else:
                if dept_clean not in normalized:
                    normalized.append(dept_clean)
        
        return normalized
    
    def clean_medical_data(self, raw_data: List[Dict[str, Any]]) -> List[CleanedMedicalData]:
        cleaned_data = []
        seen_diseases = set()
        
        for index, item in enumerate(raw_data):
            disease_name = self.clean_text(item.get('disease_name', ''))
            
            if not disease_name:
                continue
            
            if disease_name in seen_diseases:
                print(f"跳过重复疾病: {disease_name}")
                continue
            seen_diseases.add(disease_name)
            
            disease_id = self.generate_disease_id(disease_name, index + 1)
            
            alias = self.split_list(self.clean_text(item.get('alias', '')))
            
            department = self.normalize_department(self.clean_text(item.get('department', '')))
            
            symptoms = self.split_list(self.clean_text(item.get('symptoms', '')))
            causes = self.split_list(self.clean_text(item.get('causes', '')))
            treatment_methods = self.split_list(self.clean_text(item.get('treatment_methods', '')))
            medications = self.split_list(self.clean_text(item.get('medications', '')))
            prevention_methods = self.split_list(self.clean_text(item.get('prevention_methods', '')))
            diagnosis_methods = self.split_list(self.clean_text(item.get('diagnosis_methods', '')))
            risk_factors = self.split_list(self.clean_text(item.get('risk_factors', '')))
            complications = self.split_list(self.clean_text(item.get('complications', '')))
            
            source = self.clean_text(item.get('source', '')) or '未知来源'
            
            cleaned_item = CleanedMedicalData(
                disease_id=disease_id,
                disease_name=disease_name,
                alias=alias,
                department=department,
                symptoms=symptoms,
                causes=causes,
                treatment_methods=treatment_methods,
                medications=medications,
                prevention_methods=prevention_methods,
                diagnosis_methods=diagnosis_methods,
                risk_factors=risk_factors,
                complications=complications,
                source=source
            )
            
            cleaned_data.append(cleaned_item)
            print(f"已清洗数据: {disease_name} (ID: {disease_id})")
        
        return cleaned_data
    
    def save_to_json(self, cleaned_data: List[CleanedMedicalData], output_path: str) -> str:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        data_to_save = [asdict(item) for item in cleaned_data]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, ensure_ascii=False, indent=2)
        
        print(f"清洗后的数据已保存到: {output_path}")
        return output_path
    
    def save_to_csv(self, cleaned_data: List[CleanedMedicalData], output_path: str) -> str:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        if not cleaned_data:
            print("没有数据可保存")
            return None
        
        rows = []
        for item in cleaned_data:
            rows.append({
                'disease_id': item.disease_id,
                'disease_name': item.disease_name,
                'alias': '、'.join(item.alias) if item.alias else '',
                'department': '、'.join(item.department) if item.department else '',
                'symptoms': '、'.join(item.symptoms) if item.symptoms else '',
                'causes': '、'.join(item.causes) if item.causes else '',
                'treatment_methods': '、'.join(item.treatment_methods) if item.treatment_methods else '',
                'medications': '、'.join(item.medications) if item.medications else '',
                'prevention_methods': '、'.join(item.prevention_methods) if item.prevention_methods else '',
                'diagnosis_methods': '、'.join(item.diagnosis_methods) if item.diagnosis_methods else '',
                'risk_factors': '、'.join(item.risk_factors) if item.risk_factors else '',
                'complications': '、'.join(item.complications) if item.complications else '',
                'source': item.source
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        print(f"清洗后的数据已保存到: {output_path}")
        return output_path
    
    def load_raw_data(self, input_path: str) -> List[Dict[str, Any]]:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"数据文件不存在: {input_path}")
        
        if input_path.endswith('.json'):
            with open(input_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        elif input_path.endswith('.csv'):
            df = pd.read_csv(input_path, encoding='utf-8-sig')
            return df.to_dict('records')
        else:
            raise ValueError(f"不支持的文件格式: {input_path}")


def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    raw_data_path = os.path.join(base_dir, 'data', 'raw_medical_data.json')
    cleaned_json_path = os.path.join(base_dir, 'data', 'cleaned_medical_data.json')
    cleaned_csv_path = os.path.join(base_dir, 'data', 'cleaned_medical_data.csv')
    
    cleaner = DataCleaner()
    
    print("=" * 50)
    print("开始数据清洗流程")
    print("=" * 50)
    
    print(f"\n1. 加载原始数据: {raw_data_path}")
    try:
        raw_data = cleaner.load_raw_data(raw_data_path)
        print(f"   成功加载 {len(raw_data)} 条原始数据")
    except FileNotFoundError as e:
        print(f"   错误: {e}")
        print("   请先运行 crawler/medical_crawler.py 生成原始数据")
        return
    
    print("\n2. 开始数据清洗...")
    cleaned_data = cleaner.clean_medical_data(raw_data)
    print(f"   清洗完成，共 {len(cleaned_data)} 条有效数据")
    
    print("\n3. 保存清洗后的数据...")
    cleaner.save_to_json(cleaned_data, cleaned_json_path)
    cleaner.save_to_csv(cleaned_data, cleaned_csv_path)
    
    print("\n" + "=" * 50)
    print("数据清洗完成!")
    print("=" * 50)
    print(f"\n统计信息:")
    print(f"  - 原始数据量: {len(raw_data)}")
    print(f"  - 清洗后数据量: {len(cleaned_data)}")
    print(f"  - 去除重复项: {len(raw_data) - len(cleaned_data)}")
    print(f"\n输出文件:")
    print(f"  - JSON格式: {cleaned_json_path}")
    print(f"  - CSV格式: {cleaned_csv_path}")


if __name__ == "__main__":
    main()
