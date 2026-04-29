from typing import List, Tuple, Optional
import re
from medical_dictionary import MedicalDictionary


class GreedySegmentation:
    def __init__(self, dictionary: MedicalDictionary = None):
        self.dictionary = dictionary if dictionary else MedicalDictionary()
        self.max_word_length = self.dictionary.get_max_word_length()
    
    def forward_max_match(self, text: str, max_len: int = None) -> List[str]:
        if max_len is None:
            max_len = self.max_word_length
        
        if max_len <= 0:
            max_len = 4
        
        result = []
        index = 0
        text_length = len(text)
        
        while index < text_length:
            matched = False
            
            for size in range(min(max_len, text_length - index), 0, -1):
                word = text[index:index + size]
                
                if self.dictionary.contains(word):
                    result.append(word)
                    index += size
                    matched = True
                    break
            
            if not matched:
                result.append(text[index])
                index += 1
        
        return result
    
    def backward_max_match(self, text: str, max_len: int = None) -> List[str]:
        if max_len is None:
            max_len = self.max_word_length
        
        if max_len <= 0:
            max_len = 4
        
        result = []
        index = len(text)
        
        while index > 0:
            matched = False
            
            for size in range(min(max_len, index), 0, -1):
                word = text[index - size:index]
                
                if self.dictionary.contains(word):
                    result.append(word)
                    index -= size
                    matched = True
                    break
            
            if not matched:
                result.append(text[index - 1])
                index -= 1
        
        return list(reversed(result))
    
    def bidirectional_max_match(self, text: str, max_len: int = None) -> List[str]:
        forward_result = self.forward_max_match(text, max_len)
        backward_result = self.backward_max_match(text, max_len)
        
        if len(forward_result) < len(backward_result):
            return forward_result
        elif len(backward_result) < len(forward_result):
            return backward_result
        else:
            forward_single_count = sum(1 for word in forward_result if len(word) == 1)
            backward_single_count = sum(1 for word in backward_result if len(word) == 1)
            
            if forward_single_count <= backward_single_count:
                return forward_result
            else:
                return backward_result
    
    def segment_with_category(self, text: str, method: str = 'bidirectional') -> List[Tuple[str, Optional[str]]]:
        if method == 'forward':
            words = self.forward_max_match(text)
        elif method == 'backward':
            words = self.backward_max_match(text)
        elif method == 'bidirectional':
            words = self.bidirectional_max_match(text)
        else:
            raise ValueError(f"未知的分词方法: {method}")
        
        result = []
        for word in words:
            category = self.dictionary.get_category(word)
            result.append((word, category))
        
        return result
    
    def segment_text(self, text: str, method: str = 'bidirectional') -> List[str]:
        if method == 'forward':
            return self.forward_max_match(text)
        elif method == 'backward':
            return self.backward_max_match(text)
        elif method == 'bidirectional':
            return self.bidirectional_max_match(text)
        else:
            raise ValueError(f"未知的分词方法: {method}")
    
    def segment_sentences(self, text: str, method: str = 'bidirectional') -> List[List[str]]:
        sentences = re.split(r'[。！？；;.!?;]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        result = []
        for sentence in sentences:
            words = self.segment_text(sentence, method)
            result.append(words)
        
        return result
    
    def extract_medical_entities(self, text: str, method: str = 'bidirectional') -> List[Tuple[str, str]]:
        words_with_category = self.segment_with_category(text, method)
        
        medical_entities = []
        for word, category in words_with_category:
            if category and category != "其他":
                medical_entities.append((word, category))
        
        return medical_entities
    
    def add_custom_words(self, words: List[str], category: str = "其他"):
        self.dictionary.add_words(words, category)
        self.max_word_length = self.dictionary.get_max_word_length()


def demo():
    print("=" * 60)
    print("贪心算法分词演示")
    print("=" * 60)
    
    dictionary = MedicalDictionary()
    segmenter = GreedySegmentation(dictionary)
    
    test_texts = [
        "患者出现发热、头痛、咳嗽等症状，医生诊断为感冒，开了阿司匹林和布洛芬。",
        "高血压患者需要长期服用硝苯地平，定期监测血压，控制饮食。",
        "糖尿病患者应注意控制血糖，按时注射胰岛素，避免并发症。",
        "胃炎患者常有腹痛、腹胀、恶心、呕吐等症状，可服用奥美拉唑治疗。",
        "冠心病患者可能出现胸痛、胸闷、心悸等症状，需要进行心电图检查。"
    ]
    
    methods = ['forward', 'backward', 'bidirectional']
    method_names = {
        'forward': '正向最大匹配',
        'backward': '逆向最大匹配',
        'bidirectional': '双向最大匹配'
    }
    
    for text in test_texts:
        print(f"\n原文: {text}")
        print("-" * 60)
        
        for method in methods:
            words = segmenter.segment_text(text, method)
            print(f"{method_names[method]}: {' / '.join(words)}")
        
        print("\n医疗实体提取:")
        entities = segmenter.extract_medical_entities(text, 'bidirectional')
        for entity, category in entities:
            print(f"  - {entity}: {category}")
        
        print("-" * 60)
    
    print("\n" + "=" * 60)
    print("自定义词典演示")
    print("=" * 60)
    
    custom_segmenter = GreedySegmentation()
    
    custom_text = "新型冠状病毒肺炎患者需要进行核酸检测和胸部CT检查。"
    print(f"\n添加自定义词前:")
    print(f"原文: {custom_text}")
    print(f"分词结果: {' / '.join(custom_segmenter.segment_text(custom_text))}")
    
    custom_words = ["新型冠状病毒肺炎", "核酸检测", "胸部CT"]
    custom_segmenter.add_custom_words(custom_words, "疾病")
    
    print(f"\n添加自定义词后:")
    print(f"分词结果: {' / '.join(custom_segmenter.segment_text(custom_text))}")
    
    print("\n医疗实体提取:")
    entities = custom_segmenter.extract_medical_entities(custom_text)
    for entity, category in entities:
        print(f"  - {entity}: {category}")


if __name__ == "__main__":
    demo()
