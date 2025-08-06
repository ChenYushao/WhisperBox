import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from .config import config

logger = logging.getLogger(__name__)

class PostProcessor:
    def __init__(self, course_name: str):
        self.course_name = course_name
        self.course_config = config.get_course_config(course_name)
        self.course_dir = f"courses/{course_name}"
        
        self.keywords = self._load_keywords()
        self.terminology_map = self._load_terminology_map()
    
    def _load_keywords(self) -> Dict[str, List[str]]:
        keywords_file = self.course_config.get('keywords_file')
        if not keywords_file or not Path(keywords_file).exists():
            logger.warning(f"關鍵字檔案不存在: {keywords_file}")
            return self._get_default_keywords()
        
        try:
            with open(keywords_file, 'r', encoding='utf-8') as f:
                content = f.read()
                # 如果是 JSON 格式
                if keywords_file.endswith('.json'):
                    return json.loads(content)
                # 如果是純文字格式，按行讀取
                else:
                    lines = [line.strip() for line in content.split('\n') if line.strip()]
                    return {'general': lines}
        
        except Exception as e:
            logger.error(f"載入關鍵字檔案失敗: {e}")
            return self._get_default_keywords()
    
    def _get_default_keywords(self) -> Dict[str, List[str]]:
        if self.course_name == 'ziwei-astrology':
            return {
                'stars': [
                    '紫微', '天機', '太陽', '武曲', '天同', '廉貞', '天府',
                    '太陰', '貪狼', '巨門', '天相', '天梁', '七殺', '破軍'
                ],
                'palaces': [
                    '命宮', '兄弟宮', '夫妻宮', '子女宮', '財帛宮', '疾厄宮',
                    '遷移宮', '奴僕宮', '官祿宮', '田宅宮', '福德宮', '父母宮'
                ],
                'aspects': [
                    '化祿', '化權', '化科', '化忌', '祿存', '擎羊', '陀羅',
                    '火星', '鈴星', '文昌', '文曲', '左輔', '右弼', '天魁', '天鉞'
                ],
                'elements': [
                    '甲', '乙', '丙', '丁', '戊', '己', '庚', '辛', '壬', '癸',
                    '子', '丑', '寅', '卯', '辰', '巳', '午', '未', '申', '酉', '戌', '亥'
                ],
                'concepts': [
                    '本命盤', '大限', '流年', '流月', '流日', '四化', '三方四正',
                    '對宮', '會照', '同宮', '加會', '廟旺利陷', '生年四化'
                ]
            }
        else:
            return {'general': []}
    
    def _load_terminology_map(self) -> Dict[str, str]:
        terminology_map = {}
        
        # 建立術語對應表（常見錯誤轉正確術語）
        for category, terms in self.keywords.items():
            for term in terms:
                # 處理可能的同音字錯誤
                variations = self._generate_variations(term)
                for variation in variations:
                    terminology_map[variation] = term
        
        return terminology_map
    
    def _generate_variations(self, term: str) -> List[str]:
        variations = []
        
        # 紫微斗數常見同音字錯誤
        common_mistakes = {
            '紫微': ['紫薇', '子微', '紫葳'],
            '天機': ['天基', '天積', '天幾'],
            '武曲': ['武屈', '五曲', '武區'],
            '廉貞': ['廉正', '廉真', '連貞'],
            '貪狼': ['貪郎', '探狼', '貪朗'],
            '巨門': ['距門', '具門', '巨們'],
            '七殺': ['七煞', '七剎', '棲殺'],
            '破軍': ['破君', '破均', '坡軍'],
            '化祿': ['化錄', '化路', '華祿'],
            '化權': ['化全', '化詮', '華權'],
            '化科': ['化客', '化課', '華科'],
            '化忌': ['化記', '化級', '華忌'],
            '擎羊': ['青羊', '卿羊', '晴羊'],
            '陀羅': ['駝羅', '佗羅', '托羅'],
            '文昌': ['文常', '文倡', '文章'],
            '文曲': ['文區', '文屈', '文取'],
            '左輔': ['左府', '左付', '左復'],
            '右弼': ['右必', '右畢', '右比'],
            '天魁': ['天奎', '天葵', '天傀'],
            '天鉞': ['天樂', '天月', '天約']
        }
        
        if term in common_mistakes:
            variations.extend(common_mistakes[term])
        
        return variations
    
    def process_transcription(self, input_file: str, pdf_content: Optional[str] = None) -> str:
        try:
            # 讀取轉錄文本
            with open(input_file, 'r', encoding='utf-8') as f:
                text = f.read()
            
            logger.info(f"開始後處理: {input_file}")
            
            # 處理步驟
            processed_text = text
            
            # 1. 基本清理
            processed_text = self._basic_cleanup(processed_text)
            
            # 2. 術語校正
            if self.course_config.get('terminology_correction', True):
                processed_text = self._correct_terminology(processed_text)
            
            # 3. 標點符號優化
            processed_text = self._enhance_punctuation(processed_text)
            
            # 4. PDF 內容輔助校正
            if pdf_content:
                processed_text = self._pdf_assisted_correction(processed_text, pdf_content)
            
            # 5. 格式化
            processed_text = self._format_text(processed_text)
            
            # 儲存處理結果
            base_name = Path(input_file).stem
            processed_dir = f"{self.course_dir}/output/processed"
            Path(processed_dir).mkdir(parents=True, exist_ok=True)
            
            output_file = f"{processed_dir}/{base_name}.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(processed_text)
            
            logger.info(f"後處理完成: {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"後處理失敗 {input_file}: {e}")
            raise
    
    def _basic_cleanup(self, text: str) -> str:
        # 移除多餘的空白
        text = re.sub(r'\s+', ' ', text)
        
        # 移除非ASCII字符（但保留中文）
        text = re.sub(r'[^\u4e00-\u9fff\u3400-\u4dbf\w\s\.,!?;:()「」『』，。！？；：（）]', '', text)
        
        # 清理重複的標點符號
        text = re.sub(r'([，。！？；：])\1+', r'\1', text)
        
        return text.strip()
    
    def _correct_terminology(self, text: str) -> str:
        corrected_text = text
        
        # 使用術語對應表進行替換
        for wrong_term, correct_term in self.terminology_map.items():
            # 使用詞邊界匹配，避免過度替換
            pattern = r'\b' + re.escape(wrong_term) + r'\b'
            corrected_text = re.sub(pattern, correct_term, corrected_text)
        
        # 處理一些常見的模式錯誤
        corrected_text = self._pattern_corrections(corrected_text)
        
        return corrected_text
    
    def _pattern_corrections(self, text: str) -> str:
        corrections = [
            # 宮位表達方式統一
            (r'(\w+)的宮', r'\1宮'),
            (r'在(\w+)宮裡', r'在\1宮'),
            (r'(\w+)宮位', r'\1宮'),
            
            # 四化表達統一
            (r'化成(\w+)', r'化\1'),
            (r'轉化為(\w+)', r'化\1'),
            
            # 數字統一
            (r'第([一二三四五六七八九十]+)宮', lambda m: f'第{self._chinese_to_arabic(m.group(1))}宮'),
            
            # 常見口語化轉正式
            (r'這個(\w+星)', r'\1'),
            (r'那個(\w+宮)', r'\1'),
        ]
        
        corrected_text = text
        for pattern, replacement in corrections:
            corrected_text = re.sub(pattern, replacement, corrected_text)
        
        return corrected_text
    
    def _chinese_to_arabic(self, chinese_num: str) -> str:
        num_map = {
            '一': '1', '二': '2', '三': '3', '四': '4', '五': '5',
            '六': '6', '七': '7', '八': '8', '九': '9', '十': '10',
            '十一': '11', '十二': '12'
        }
        return num_map.get(chinese_num, chinese_num)
    
    def _enhance_punctuation(self, text: str) -> str:
        # 在適當的地方加入標點符號
        enhanced_text = text
        
        # 句子結尾處理
        enhanced_text = re.sub(r'([。！？])(\w)', r'\1\n\2', enhanced_text)
        
        # 段落分隔
        enhanced_text = re.sub(r'([。！？])\s*([那麼|所以|因此|然後|接下來])', r'\1\n\n\2', enhanced_text)
        
        return enhanced_text
    
    def _pdf_assisted_correction(self, text: str, pdf_content: str) -> str:
        # 從 PDF 中提取關鍵術語進行校正
        pdf_terms = self._extract_terms_from_pdf(pdf_content)
        
        # 使用 PDF 中的術語進行額外校正
        corrected_text = text
        for term in pdf_terms:
            if len(term) > 1:  # 忽略單字
                # 找到相似的錯誤表達並替換
                variations = self._find_similar_expressions(text, term)
                for variation in variations:
                    corrected_text = corrected_text.replace(variation, term)
        
        return corrected_text
    
    def _extract_terms_from_pdf(self, pdf_content: str) -> List[str]:
        terms = []
        
        # 提取所有中文詞彙（2-4字）
        chinese_terms = re.findall(r'[\u4e00-\u9fff]{2,4}', pdf_content)
        
        # 過濾出可能的專業術語
        for term in chinese_terms:
            if self._is_likely_terminology(term):
                terms.append(term)
        
        return list(set(terms))  # 去重
    
    def _is_likely_terminology(self, term: str) -> bool:
        # 判斷是否可能是專業術語
        for category, known_terms in self.keywords.items():
            if term in known_terms:
                return True
        
        # 檢查是否包含常見術語字符
        terminology_chars = {'星', '宮', '化', '祿', '權', '科', '忌', '天', '太', '武', '廉'}
        return any(char in terminology_chars for char in term)
    
    def _find_similar_expressions(self, text: str, target_term: str) -> List[str]:
        # 簡化版相似性檢測
        similar_expressions = []
        
        # 使用正則表達式找到相似的表達
        words = re.findall(r'[\u4e00-\u9fff]+', text)
        
        for word in words:
            if len(word) == len(target_term) and word != target_term:
                # 計算字符相似度
                similarity = sum(1 for i, char in enumerate(word) 
                               if i < len(target_term) and char == target_term[i])
                
                if similarity >= len(target_term) * 0.7:  # 70% 相似度
                    similar_expressions.append(word)
        
        return similar_expressions
    
    def _format_text(self, text: str) -> str:
        # 最終格式化
        formatted_text = text
        
        # 確保段落間有適當間距
        formatted_text = re.sub(r'\n\n+', '\n\n', formatted_text)
        
        # 移除行首空白
        formatted_text = re.sub(r'^\s+', '', formatted_text, flags=re.MULTILINE)
        
        return formatted_text.strip()
    
    def create_summary(self, processed_file: str) -> str:
        with open(processed_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 提取關鍵資訊生成摘要
        summary = self._extract_key_points(content)
        
        # 儲存摘要
        base_name = Path(processed_file).stem
        summary_file = f"{self.course_dir}/output/processed/{base_name}_summary.txt"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(summary)
        
        return summary_file
    
    def _extract_key_points(self, content: str) -> str:
        # 簡化版關鍵點提取
        sentences = re.split(r'[。！？]', content)
        
        key_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10:  # 忽略過短的句子
                # 檢查是否包含重要術語
                if any(term in sentence for terms_list in self.keywords.values() for term in terms_list):
                    key_sentences.append(sentence + '。')
        
        return '\n'.join(key_sentences[:20])  # 最多20個關鍵句