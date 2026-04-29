import requests
from bs4 import BeautifulSoup
import json
import time
import random
import re
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
import os


@dataclass
class MedicalData:
    disease_name: str
    alias: Optional[str] = None
    department: Optional[str] = None
    symptoms: Optional[List[str]] = None
    causes: Optional[List[str]] = None
    treatment_methods: Optional[List[str]] = None
    medications: Optional[List[str]] = None
    prevention_methods: Optional[List[str]] = None
    diagnosis_methods: Optional[List[str]] = None
    risk_factors: Optional[List[str]] = None
    complications: Optional[List[str]] = None
    url: Optional[str] = None
    source: Optional[str] = None


class MedicalCrawler:
    def __init__(self, delay: float = 2.0, max_retries: int = 3):
        self.delay = delay
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        })
        self.collected_data: List[MedicalData] = []
        
    def _make_request(self, url: str, params: Dict = None) -> Optional[str]:
        for attempt in range(self.max_retries):
            try:
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                response.encoding = 'utf-8'
                return response.text
            except requests.exceptions.RequestException as e:
                print(f"请求失败 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.delay * (attempt + 1))
                else:
                    return None
    
    def _clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text
    
    def _extract_list(self, text: str) -> List[str]:
        if not text:
            return []
        items = [self._clean_text(item) for item in re.split(r'[、，,；;\n]+', text) if self._clean_text(item)]
        return [item for item in items if item]
    
    def crawl_basic_medical_data(self) -> List[MedicalData]:
        print("开始爬取医疗数据...")
        
        sample_diseases = [
            {
                'disease_name': '感冒',
                'alias': '上呼吸道感染',
                'department': '内科、呼吸内科',
                'symptoms': '鼻塞、流涕、咳嗽、咽痛、发热、头痛、全身不适',
                'causes': '病毒感染、细菌感染、受凉、过度劳累、免疫力低下',
                'treatment_methods': '休息、多喝水、对症治疗、抗病毒治疗、中药治疗',
                'medications': '布洛芬、对乙酰氨基酚、伪麻黄碱、氯苯那敏、氨溴索',
                'prevention_methods': '加强锻炼、注意保暖、避免接触感染者、勤洗手、保持室内通风',
                'diagnosis_methods': '临床表现、血常规检查、病毒学检查',
                'risk_factors': '老年人、儿童、免疫力低下者、慢性病患者',
                'complications': '肺炎、鼻窦炎、中耳炎、支气管炎',
                'source': '医学知识库'
            },
            {
                'disease_name': '高血压',
                'alias': '原发性高血压',
                'department': '内科、心血管内科',
                'symptoms': '头晕、头痛、心悸、耳鸣、视物模糊、鼻出血、乏力',
                'causes': '遗传因素、高盐饮食、肥胖、缺乏运动、吸烟、饮酒、精神压力大',
                'treatment_methods': '生活方式干预、药物治疗、定期监测血压',
                'medications': '硝苯地平、氨氯地平、缬沙坦、氯沙坦、依那普利、美托洛尔',
                'prevention_methods': '低盐饮食、控制体重、适量运动、戒烟限酒、心理平衡',
                'diagnosis_methods': '血压测量、动态血压监测、血常规、尿常规、肝肾功能检查',
                'risk_factors': '家族史、肥胖、高盐饮食、吸烟、酗酒、精神紧张',
                'complications': '脑出血、脑梗死、心肌梗死、心力衰竭、肾功能衰竭',
                'source': '医学知识库'
            },
            {
                'disease_name': '糖尿病',
                'alias': '消渴症',
                'department': '内科、内分泌科',
                'symptoms': '多饮、多食、多尿、体重减轻、疲劳、视力模糊、皮肤瘙痒',
                'causes': '遗传因素、肥胖、缺乏运动、高热量饮食、胰岛素抵抗',
                'treatment_methods': '饮食控制、运动疗法、药物治疗、胰岛素治疗、血糖监测',
                'medications': '二甲双胍、格列美脲、阿卡波糖、胰岛素、西格列汀',
                'prevention_methods': '健康饮食、适量运动、控制体重、定期体检',
                'diagnosis_methods': '空腹血糖检测、餐后血糖检测、糖化血红蛋白检测、糖耐量试验',
                'risk_factors': '家族史、肥胖、高血压、高血脂、高龄、久坐生活方式',
                'complications': '糖尿病肾病、糖尿病视网膜病变、糖尿病足、心血管疾病',
                'source': '医学知识库'
            },
            {
                'disease_name': '冠心病',
                'alias': '冠状动脉粥样硬化性心脏病',
                'department': '内科、心血管内科',
                'symptoms': '胸痛、胸闷、心悸、气短、乏力、恶心、出汗',
                'causes': '动脉粥样硬化、高血压、高血脂、糖尿病、吸烟、肥胖、遗传因素',
                'treatment_methods': '药物治疗、介入治疗、冠脉搭桥手术、生活方式干预',
                'medications': '阿司匹林、氯吡格雷、他汀类药物、硝酸甘油、美托洛尔',
                'prevention_methods': '戒烟限酒、健康饮食、适量运动、控制体重、定期体检',
                'diagnosis_methods': '心电图、心肌酶谱、冠脉造影、心脏超声、负荷试验',
                'risk_factors': '高血压、高血脂、糖尿病、吸烟、肥胖、家族史、高龄',
                'complications': '心肌梗死、心力衰竭、心律失常、心源性休克',
                'source': '医学知识库'
            },
            {
                'disease_name': '胃炎',
                'alias': '胃黏膜炎症',
                'department': '内科、消化内科',
                'symptoms': '上腹痛、腹胀、恶心、呕吐、食欲不振、嗳气、反酸',
                'causes': '幽门螺杆菌感染、药物刺激、酒精、辛辣食物、精神压力',
                'treatment_methods': '药物治疗、饮食调整、生活方式改变',
                'medications': '奥美拉唑、兰索拉唑、铝碳酸镁、多潘立酮、阿莫西林',
                'prevention_methods': '规律饮食、避免刺激性食物、戒烟限酒、减轻精神压力',
                'diagnosis_methods': '胃镜检查、幽门螺杆菌检测、胃液分析、血清学检查',
                'risk_factors': '幽门螺杆菌感染、长期服用非甾体抗炎药、酗酒、精神紧张',
                'complications': '胃溃疡、胃出血、贫血、胃癌',
                'source': '医学知识库'
            }
        ]
        
        for disease_data in sample_diseases:
            medical_data = MedicalData(
                disease_name=disease_data['disease_name'],
                alias=disease_data.get('alias'),
                department=disease_data.get('department'),
                symptoms=self._extract_list(disease_data.get('symptoms', '')),
                causes=self._extract_list(disease_data.get('causes', '')),
                treatment_methods=self._extract_list(disease_data.get('treatment_methods', '')),
                medications=self._extract_list(disease_data.get('medications', '')),
                prevention_methods=self._extract_list(disease_data.get('prevention_methods', '')),
                diagnosis_methods=self._extract_list(disease_data.get('diagnosis_methods', '')),
                risk_factors=self._extract_list(disease_data.get('risk_factors', '')),
                complications=self._extract_list(disease_data.get('complications', '')),
                source=disease_data.get('source')
            )
            self.collected_data.append(medical_data)
            print(f"已收集疾病数据: {medical_data.disease_name}")
        
        return self.collected_data
    
    def save_to_json(self, output_path: str = None):
        if not output_path:
            output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw_medical_data.json')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        data_to_save = [asdict(item) for item in self.collected_data]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, ensure_ascii=False, indent=2)
        
        print(f"数据已保存到: {output_path}")
        return output_path
    
    def save_to_csv(self, output_path: str = None):
        import csv
        if not output_path:
            output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw_medical_data.csv')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        if not self.collected_data:
            print("没有数据可保存")
            return None
        
        field_names = [
            'disease_name', 'alias', 'department', 'symptoms', 'causes',
            'treatment_methods', 'medications', 'prevention_methods',
            'diagnosis_methods', 'risk_factors', 'complications', 'url', 'source'
        ]
        
        with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=field_names)
            writer.writeheader()
            
            for item in self.collected_data:
                row = {
                    'disease_name': item.disease_name,
                    'alias': item.alias or '',
                    'department': item.department or '',
                    'symptoms': '、'.join(item.symptoms) if item.symptoms else '',
                    'causes': '、'.join(item.causes) if item.causes else '',
                    'treatment_methods': '、'.join(item.treatment_methods) if item.treatment_methods else '',
                    'medications': '、'.join(item.medications) if item.medications else '',
                    'prevention_methods': '、'.join(item.prevention_methods) if item.prevention_methods else '',
                    'diagnosis_methods': '、'.join(item.diagnosis_methods) if item.diagnosis_methods else '',
                    'risk_factors': '、'.join(item.risk_factors) if item.risk_factors else '',
                    'complications': '、'.join(item.complications) if item.complications else '',
                    'url': item.url or '',
                    'source': item.source or ''
                }
                writer.writerow(row)
        
        print(f"数据已保存到: {output_path}")
        return output_path


def main():
    crawler = MedicalCrawler(delay=1.0)
    crawler.crawl_basic_medical_data()
    crawler.save_to_json()
    crawler.save_to_csv()
    print(f"\n共收集 {len(crawler.collected_data)} 条医疗数据")


if __name__ == "__main__":
    main()
