import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
from .config import config

logger = logging.getLogger(__name__)

class PostProcessor:
    def __init__(self, course_name: str):
        self.course_name = course_name
        self.course_config = config.get_course_config(course_name)
        self.course_dir = f"courses/{course_name}"
        
        self.common_mistakes = self._load_common_mistakes()
        self.terminology_map = self._load_terminology_map()
        
        # 初始化術語統計追蹤
        self.key_usage_stats = self._initialize_key_stats()
        self.pattern_usage_stats = {}
    
    
    def _load_common_mistakes(self) -> Dict[str, List[str]]:
        """
        從關鍵字檔案中載入常見同音字錯誤映射
        如果檔案中沒有 common_mistakes 區段，返回備援字典
        """
        keywords_file = self.course_config.get('keywords_file')
        if not keywords_file:
            logger.error("未配置 keywords_file 路徑")
            return self._get_default_common_mistakes()
        
        if not Path(keywords_file).exists():
            logger.error(f"關鍵字檔案不存在: {keywords_file}")
            return self._get_default_common_mistakes()
        
        try:
            with open(keywords_file, 'r', encoding='utf-8') as f:
                content = f.read()
                if keywords_file.endswith('.json'):
                    data = json.loads(content)
                    common_mistakes = data.get('common_mistakes', {})
                    if common_mistakes:
                        logger.info(f"從外部檔案載入 {len(common_mistakes)} 個同音字映射")
                        return common_mistakes
                    else:
                        logger.warning("關鍵字檔案中沒有找到 common_mistakes 區段，使用預設映射")
                        return self._get_default_common_mistakes()
                else:
                    logger.warning("非 JSON 格式的關鍵字檔案不支援 common_mistakes，使用預設映射")
                    return self._get_default_common_mistakes()
        
        except Exception as e:
            logger.error(f"載入同音字映射失敗: {e}，使用預設映射")
            return self._get_default_common_mistakes()
    
    def _get_default_common_mistakes(self) -> Dict[str, List[str]]:
        """
        當外部檔案不可用時返回空字典，強制使用外部配置
        """
        logger.warning("外部同音字配置不可用，返回空映射")
        logger.info("請確保關鍵字檔案包含完整的 common_mistakes 配置")
        return {}
    
    def _load_terminology_map(self) -> Dict[str, str]:
        terminology_map = {}
        
        # 直接從 common_mistakes 建立術語對應表
        for correct_term, wrong_variants in self.common_mistakes.items():
            for wrong_term in wrong_variants:
                terminology_map[wrong_term] = correct_term
        
        return terminology_map
    
    def _initialize_key_stats(self) -> Dict[str, Dict]:
        """
        初始化所有術語 keys 的統計結構
        """
        key_stats = {}
        
        # 為每個正確術語 (key) 初始化統計
        for correct_term, wrong_variants in self.common_mistakes.items():
            key_stats[correct_term] = {
                'total_usage': 0,  # 這個 key 總共被使用多少次
                'variant_usage': {}  # 每個錯誤變體的使用次數
            }
            
            # 為每個錯誤變體初始化計數器
            for wrong_variant in wrong_variants:
                key_stats[correct_term]['variant_usage'][wrong_variant] = 0
        
        logger.info(f"初始化了 {len(key_stats)} 個術語 key 的統計結構")
        return key_stats
    
    
    def _extract_plain_text(self, text: str) -> str:
        """
        從時間戳格式的文字中提取純文字
        例如: [00:00:00 - 00:00:05] 文字內容 → 文字內容
        """
        # 檢查是否為時間戳格式
        timestamp_pattern = r'\[\d{2}:\d{2}:\d{2} - \d{2}:\d{2}:\d{2}\]\s*'
        
        if re.search(timestamp_pattern, text):
            # 提取所有時間戳後的文字內容
            segments = re.findall(timestamp_pattern + r'([^\[\n]+)', text)
            # 合併所有文字段落，用空格分隔
            plain_text = ' '.join(segment.strip() for segment in segments if segment.strip())
            logger.info("檢測到時間戳格式，已提取純文字")
            return plain_text
        else:
            # 如果不是時間戳格式，直接返回原文
            return text
    
    def _process_segments_based_punctuation(self, json_data: Dict) -> str:
        """
        基於 JSON 轉錄數據的時間戳信息，智能生成標點符號和句子分隔
        
        Args:
            json_data: Whisper 轉錄的 JSON 數據，包含 segments 信息
            
        Returns:
            處理後的帶標點符號的文本
        """
        if not json_data.get('segments'):
            logger.warning("JSON 數據中沒有找到 segments，使用原始文本")
            return json_data.get('text', '')
        
        segments = json_data['segments']
        processed_segments = []
        
        for i, segment in enumerate(segments):
            text = segment.get('text', '').strip()
            if not text:
                continue
                
            # 獲取段落長度
            text_length = len(text)
            
            # 移除已有的標點符號（除了中文標點）
            text = re.sub(r'[^\u4e00-\u9fff\u3400-\u4dbf\w\s，。！？；：（）「」『』]', '', text)
            text = text.strip()
            
            if not text:
                continue
            
            # 處理語氣詞和填充詞
            text = self._process_filler_words(text)
            
            # 根據文本長度決定標點符號
            if text_length <= 15:
                # 短段落：通常是語氣詞或簡短表達，用逗號連接
                if not self._ends_with_punctuation(text):
                    if self._is_sentence_ending(text) or i == len(segments) - 1:
                        text += '。'
                    else:
                        text += '，'
            elif text_length <= 35:
                # 中等段落：獨立的句子或短語，添加句號
                if not self._ends_with_punctuation(text):
                    text += '。'
            else:
                # 長段落：添加句號
                if not self._ends_with_punctuation(text):
                    text += '。'
            
            processed_segments.append(text)
        
        # 合併所有段落，適當添加換行
        result = self._combine_segments(processed_segments)
        
        logger.info(f"基於時間戳處理了 {len(segments)} 個語音段落")
        return result
    
    def _process_filler_words(self, text: str) -> str:
        """處理語氣詞和填充詞"""
        # 簡化：只移除明顯的語氣詞
        text = re.sub(r'^(呃|額|嗯)+\s*', '', text)  # 開頭語氣詞
        text = re.sub(r'\s*(呃|額|嗯)+$', '', text)  # 結尾語氣詞
        
        return text.strip()
    
    def _ends_with_punctuation(self, text: str) -> bool:
        """檢查文本是否以標點符號結尾"""
        return bool(re.search(r'[。！？；：]$', text))
    
    def _is_sentence_ending(self, text: str) -> bool:
        """判斷是否為句子結尾的表達"""
        ending_patterns = [
            r'(好|了|吧|呢|嗎|啊)$',  # 語氣助詞
            r'(這樣|那樣|如此)$',      # 總結性詞語
            r'(所以|因此|總之)$',      # 結論性詞語
        ]
        
        for pattern in ending_patterns:
            if re.search(pattern, text):
                return True
        return False
    
    
    def _combine_segments(self, segments: List[str]) -> str:
        """合併處理後的段落，適當添加換行"""
        if not segments:
            return ''
        
        result_lines = []
        current_line = []
        current_length = 0
        
        for i, segment in enumerate(segments):
            segment_length = len(segment)
            
            # 檢查是否應該換行的標點符號
            should_break = segment.endswith(('。', '！', '？', '；'))
            
            # 添加段落到當前行
            current_line.append(segment)
            current_length += segment_length
            
            # 決定是否換行
            if should_break:
                # 以句號、感嘆號、問號、分號結尾時換行
                result_lines.append(''.join(current_line))
                current_line = []
                current_length = 0
            elif current_length > 50:
                # 當前行太長時強制換行（調整為50字符，更適合中文）
                result_lines.append(''.join(current_line))
                current_line = []
                current_length = 0
        
        # 處理最後一行
        if current_line:
            result_lines.append(''.join(current_line))
        
        return '\n'.join(result_lines)
    
    def process_transcription(self, input_file: str) -> str:
        try:
            logger.info(f"開始後處理: {input_file}")
            
            # 檢測是否為 JSON 格式並讀取數據
            input_path = Path(input_file)
            is_json_format = input_path.suffix.lower() == '.json'
            
            if is_json_format:
                # 讀取 JSON 格式的轉錄文件
                with open(input_file, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                
                # 優先使用基於時間戳的標點符號處理
                if json_data.get('segments'):
                    logger.info("使用基於時間戳的標點符號處理")
                    processed_text = self._process_segments_based_punctuation(json_data)
                else:
                    # 如果沒有 segments，使用原始文本
                    processed_text = json_data.get('text', '')
            else:
                # 讀取純文字格式的轉錄文件（向後兼容）
                with open(input_file, 'r', encoding='utf-8') as f:
                    text = f.read()
                processed_text = self._extract_plain_text(text)
            
            # 2. 基本清理
            processed_text = self._basic_cleanup(processed_text)
            
            # 3. 術語校正
            if self.course_config.get('terminology_correction', True):
                processed_text = self._correct_terminology(processed_text)
            
            
            # 5. 最終格式化
            processed_text = self._format_text(processed_text)
            
            # 儲存處理結果
            base_name = input_path.stem
            processed_dir = f"{self.course_dir}/output/processed"
            Path(processed_dir).mkdir(parents=True, exist_ok=True)
            
            output_file = f"{processed_dir}/{base_name}.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(processed_text)
            
            # 生成並保存術語使用統計
            if self.course_config.get('terminology_correction', True):
                stats_report = self._generate_key_usage_stats()
                self._save_key_usage_stats(stats_report, base_name)
                
                # 記錄統計摘要到日誌
                summary = stats_report['summary']
                logger.info(f"術語統計 - 總計: {summary['total_keys']}, "
                           f"已使用: {summary['used_keys']} ({summary['usage_rate']}), "
                           f"未使用: {summary['unused_keys']}, "
                           f"替換次數: {summary['total_replacements']}")
            
            logger.info(f"後處理完成: {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"後處理失敗 {input_file}: {e}")
            raise
    
    def _basic_cleanup(self, text: str) -> str:
        # 移除多餘的空白，但保留換行符
        text = re.sub(r'[^\S\n]+', ' ', text)  # 壓縮空格但保留換行
        text = re.sub(r'\n\n+', '\n\n', text)  # 清理多餘的連續換行
        
        # 移除非ASCII字符（但保留中文）
        text = re.sub(r'[^\u4e00-\u9fff\u3400-\u4dbf\w\s\.,!?;:()「」『』，。！？；：（）]', '', text)
        
        # 清理重複的標點符號
        text = re.sub(r'([，。！？；：])\1+', r'\1', text)
        
        return text.strip()
    
    def _correct_terminology(self, text: str) -> str:
        corrected_text = text
        replacement_count = 0
        
        # 創建按長度降序排列的術語映射，避免短詞干擾長詞替換
        sorted_terms = sorted(self.terminology_map.items(), 
                             key=lambda x: len(x[0]), reverse=True)
        
        # 使用術語對應表進行替換
        for wrong_term, correct_term in sorted_terms:
            if wrong_term in corrected_text:
                old_text = corrected_text
                # 計算這個錯誤變體出現的次數
                occurrence_count = corrected_text.count(wrong_term)
                
                # 直接字符串替換，不使用詞邊界（中文不適用）
                corrected_text = corrected_text.replace(wrong_term, correct_term)
                if corrected_text != old_text:
                    replacement_count += occurrence_count
                    
                    # 更新統計資料
                    if correct_term in self.key_usage_stats:
                        self.key_usage_stats[correct_term]['total_usage'] += occurrence_count
                        self.key_usage_stats[correct_term]['variant_usage'][wrong_term] += occurrence_count
                    
                    logger.debug(f"術語校正: {wrong_term} → {correct_term} ({occurrence_count} 次)")
        
        # 處理一些常見的模式錯誤
        corrected_text = self._pattern_corrections(corrected_text)
        
        if replacement_count > 0:
            logger.info(f"完成術語校正，共替換 {replacement_count} 個術語")
        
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
    
    
    
    
    def _format_text(self, text: str) -> str:
        # 最終格式化
        formatted_text = text
        
        # 確保段落間有適當間距
        formatted_text = re.sub(r'\n\n+', '\n\n', formatted_text)
        
        # 移除行首空白
        formatted_text = re.sub(r'^\s+', '', formatted_text, flags=re.MULTILINE)
        
        return formatted_text.strip()
    
    def _generate_key_usage_stats(self) -> Dict:
        """
        生成術語 key 使用統計報告
        """
        # 分離已使用和未使用的 keys
        used_keys = {}
        unused_keys = []
        key_details = {}
        
        for correct_term, stats in self.key_usage_stats.items():
            if stats['total_usage'] > 0:
                used_keys[correct_term] = stats['total_usage']
                key_details[correct_term] = stats['variant_usage']
            else:
                unused_keys.append(correct_term)
        
        # 計算統計摘要
        total_keys = len(self.key_usage_stats)
        used_count = len(used_keys)
        unused_count = len(unused_keys)
        usage_rate = (used_count / total_keys * 100) if total_keys > 0 else 0
        
        # 計算總替換次數
        total_replacements = sum(used_keys.values())
        
        stats_report = {
            'timestamp': datetime.now().isoformat(),
            'used_keys': dict(sorted(used_keys.items(), key=lambda x: x[1], reverse=True)),
            'unused_keys': sorted(unused_keys),
            'key_details': key_details,
            'summary': {
                'total_keys': total_keys,
                'used_keys': used_count,
                'unused_keys': unused_count,
                'usage_rate': f"{usage_rate:.1f}%",
                'total_replacements': total_replacements
            }
        }
        
        return stats_report
    
    def _save_key_usage_stats(self, stats_report: Dict, base_name: str) -> None:
        """
        保存術語使用統計到檔案
        """
        # 確保統計目錄存在
        stats_dir = f"{self.course_dir}/output/statistics"
        Path(stats_dir).mkdir(parents=True, exist_ok=True)
        
        # 保存詳細統計 JSON
        json_file = f"{stats_dir}/{base_name}_key_usage_stats.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(stats_report, f, ensure_ascii=False, indent=2)
        
        # 生成可讀的摘要報告
        summary_file = f"{stats_dir}/{base_name}_key_usage_summary.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("術語校正 Key 使用統計報告\n")
            f.write("=" * 30 + "\n")
            f.write(f"處理時間: {stats_report['timestamp']}\n")
            f.write(f"檔案: {base_name}\n\n")
            
            # 摘要統計
            summary = stats_report['summary']
            f.write("摘要統計:\n")
            f.write(f"- 總術語數: {summary['total_keys']}\n")
            f.write(f"- 已使用術語: {summary['used_keys']} ({summary['usage_rate']})\n")
            f.write(f"- 未使用術語: {summary['unused_keys']} ({100-float(summary['usage_rate'][:-1]):.1f}%)\n")
            f.write(f"- 總替換次數: {summary['total_replacements']}\n\n")
            
            # 最常使用的術語
            if stats_report['used_keys']:
                f.write("最常被校正的術語 (Top 10):\n")
                for i, (key, count) in enumerate(list(stats_report['used_keys'].items())[:10], 1):
                    f.write(f"{i:2d}. {key}: {count} 次替換\n")
                f.write("\n")
            
            # 未使用的術語列表
            if stats_report['unused_keys']:
                f.write("從未被使用的術語 Keys:\n")
                for unused_key in stats_report['unused_keys']:
                    # 顯示該 key 對應的錯誤變體
                    variants = list(self.common_mistakes.get(unused_key, []))
                    variants_str = ", ".join(variants) if variants else "無變體"
                    f.write(f"- {unused_key} (錯誤變體: {variants_str})\n")
        
        logger.info(f"術語統計報告已保存: {json_file} 和 {summary_file}")
    
