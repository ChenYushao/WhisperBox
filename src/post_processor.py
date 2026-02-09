import re
import json
from pathlib import Path
from typing import Dict, List, Optional, Set
import logging
from datetime import datetime
from pypinyin import pinyin, Style
from .config import config

logger = logging.getLogger(__name__)

class PostProcessor:
    def __init__(self, course_name: str):
        self.course_name = course_name
        self.course_config = config.get_course_config(course_name)
        self.course_dir = f"courses/{course_name}"
        
        self.s2t_safe_map = self._build_safe_s2t_map()
        self.common_mistakes = self._load_common_mistakes()
        self.terminology_map = self._load_terminology_map()
        
        # 初始化術語統計追蹤
        self.key_usage_stats = self._initialize_key_stats()
    
    
    def _build_safe_s2t_map(self) -> Dict[str, str]:
        """
        建立安全的簡轉繁映射：只包含簡體專用字（繁體中不存在的字形）。
        排除繁簡共用字如「只/隻」「干/幹」「發/髮」等，避免誤轉。
        """
        # 簡體專用字 → 繁體對應（這些字形在繁體中不使用）
        safe_map = {
            '禄': '祿', '与': '與', '为': '為', '义': '義',
            '书': '書', '买': '賣', '亲': '親', '从': '從',
            '众': '眾', '会': '會', '传': '傳', '伟': '偉',
            '体': '體', '佣': '傭', '来': '來', '侠': '俠',
            '俭': '儉', '个': '個', '们': '們', '伦': '倫',
            '亿': '億', '仅': '僅', '价': '價', '仓': '倉',
            '创': '創', '则': '則', '动': '動', '务': '務',
            '劳': '勞', '势': '勢', '华': '華', '协': '協',
            '单': '單', '历': '歷', '压': '壓', '厅': '廳',
            '县': '縣', '叶': '葉', '号': '號', '听': '聽',
            '吨': '噸', '响': '響', '问': '問', '国': '國',
            '图': '圖', '团': '團', '园': '園', '围': '圍',
            '圣': '聖', '场': '場', '坏': '壞', '块': '塊',
            '声': '聲', '处': '處', '备': '備', '头': '頭',
            '夺': '奪', '奖': '獎', '妇': '婦', '妈': '媽',
            '学': '學', '宝': '寶', '实': '實', '宫': '宮',
            '对': '對', '寿': '壽', '将': '將', '导': '導',
            '层': '層', '岁': '歲', '岛': '島', '师': '師',
            '带': '帶', '帮': '幫', '广': '廣', '庆': '慶',
            '应': '應', '开': '開', '异': '異', '张': '張',
            '归': '歸', '当': '當', '录': '錄', '径': '徑',
            '总': '總', '惊': '驚', '战': '戰', '护': '護',
            '报': '報', '担': '擔', '择': '擇', '据': '據',
            '损': '損', '换': '換', '挡': '擋', '挣': '掙',
            '挤': '擠', '挥': '揮', '捞': '撈', '掷': '擲',
            '摆': '擺', '摇': '搖', '数': '數',
            '时': '時', '显': '顯', '晒': '曬', '暂': '暫',
            '条': '條', '东': '東', '极': '極', '构': '構',
            '标': '標', '样': '樣', '桥': '橋', '机': '機',
            '权': '權', '杂': '雜', '检': '檢', '楼': '樓',
            '欢': '歡', '殡': '殯', '气': '氣', '汇': '匯',
            '汉': '漢', '没': '沒', '沟': '溝', '泪': '淚',
            '泽': '澤', '浅': '淺', '测': '測', '济': '濟',
            '浑': '渾', '满': '滿', '渐': '漸', '温': '溫',
            '湾': '灣', '灵': '靈', '灿': '燦', '点': '點',
            '热': '熱', '爱': '愛', '牵': '牽', '犹': '猶',
            '独': '獨', '猎': '獵', '现': '現', '环': '環',
            '电': '電', '画': '畫', '畅': '暢', '疗': '療',
            '盖': '蓋', '监': '監', '盘': '盤', '码': '碼',
            '确': '確', '础': '礎', '礼': '禮', '离': '離',
            '种': '種', '积': '積', '称': '稱', '稳': '穩',
            '穷': '窮', '竞': '競', '节': '節', '范': '範',
            '经': '經', '结': '結', '给': '給', '绝': '絕',
            '统': '統', '继': '繼', '绩': '績', '续': '續',
            '维': '維', '综': '綜', '绿': '綠', '缘': '緣',
            '网': '網', '罗': '羅', '职': '職', '联': '聯',
            '脑': '腦', '脉': '脈', '脸': '臉',
            '艰': '艱', '艺': '藝', '获': '獲',
            '虑': '慮', '虽': '雖', '蚀': '蝕', '补': '補',
            '观': '觀', '规': '規', '视': '視', '览': '覽',
            '认': '認', '让': '讓', '议': '議', '记': '記',
            '讲': '講', '许': '許', '论': '論', '设': '設',
            '证': '證', '评': '評', '识': '識', '诗': '詩',
            '试': '試', '话': '話', '该': '該', '详': '詳',
            '语': '語', '误': '誤', '说': '說', '请': '請',
            '读': '讀', '课': '課', '谁': '誰', '调': '調',
            '谢': '謝', '质': '質', '贝': '貝', '财': '財',
            '账': '賬', '费': '費', '资': '資', '赚': '賺',
            '赛': '賽', '赶': '趕', '趋': '趨',
            '轮': '輪', '转': '轉', '车': '車', '轨': '軌',
            '轻': '輕', '载': '載', '辑': '輯', '边': '邊',
            '达': '達', '过': '過', '运': '運', '还': '還',
            '这': '這', '进': '進', '远': '遠', '连': '連',
            '选': '選', '适': '適', '递': '遞',
            '逻': '邏', '遗': '遺', '邮': '郵', '郑': '鄭',
            '释': '釋', '钱': '錢', '铁': '鐵',
            '链': '鏈', '锁': '鎖', '锋': '鋒', '错': '錯',
            '键': '鍵', '镇': '鎮', '长': '長', '门': '門',
            '闭': '閉', '间': '間', '闲': '閒',
            '阅': '閱', '队': '隊', '阳': '陽', '阴': '陰',
            '阶': '階', '际': '際', '险': '險', '随': '隨',
            '难': '難', '雾': '霧', '韩': '韓',
            '静': '靜', '页': '頁', '顶': '頂', '项': '項',
            '须': '須', '顾': '顧', '颗': '顆', '风': '風',
            '饭': '飯', '马': '馬', '验': '驗', '骗': '騙',
            '鱼': '魚', '鸡': '雞', '鸣': '鳴', '麦': '麥',
            '黄': '黃', '齐': '齊', '齿': '齒', '龙': '龍',
            '龟': '龜',
        }
        return safe_map

    def _safe_s2t_convert(self, text: str) -> str:
        """逐字檢查，只替換簡體專用字，不動繁簡共用字"""
        result = []
        for char in text:
            result.append(self.s2t_safe_map.get(char, char))
        return ''.join(result)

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
            text = re.sub(r'[^\u4e00-\u9fff\u3400-\u4dbf\w\s，。！？；：（）「」『』、—…]', '', text)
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
            
            # 2. 基本清理（重置統計，確保多檔處理時各檔獨立）
            self.key_usage_stats = self._initialize_key_stats()
            processed_text = self._basic_cleanup(processed_text)

            # 3. 簡體轉繁體（安全模式：只轉換簡體專用字，不動繁簡共用字）
            processed_text = self._safe_s2t_convert(processed_text)
            logger.info("已執行簡體轉繁體（安全模式）")

            # 4. 術語校正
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
            
            # 拼音比對自動發現未知變體
            if self.course_config.get('pinyin_discovery', False):
                pinyin_report = self._discover_pinyin_variants(processed_text)
                self._save_pinyin_suggestions(pinyin_report, base_name)
                matches = pinyin_report['summary']['matches_found']
                logger.info(f"拼音比對 - 發現 {matches} 個潛在未知變體")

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
        text = re.sub(r'[^\u4e00-\u9fff\u3400-\u4dbf\w\s\.,!?;:()「」『』，。！？；：（）、—…]', '', text)
        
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
        # 宮位名稱前綴白名單，避免匹配到無關文字
        gong_names = '命|財帛|官祿|事業|夫妻|子女|兄弟|父母|田宅|福德|疾厄|遷移|交友|奴僕|本|對'
        star_names = '紫微|天機|太陽|武曲|天同|廉貞|天府|太陰|貪狼|巨門|天相|天梁|七殺|破軍'

        corrections = [
            # 宮位表達方式統一（限定已知宮位名稱）
            (rf'在({gong_names})宮裡', r'在\1宮'),

            # 四化表達統一（限定四化關鍵字）
            (r'化成([祿權科忌])', r'化\1'),
            (r'轉化為([祿權科忌])', r'化\1'),

            # 數字統一
            (r'第([一二三四五六七八九十]+)宮', lambda m: f'第{self._chinese_to_arabic(m.group(1))}宮'),

            # 常見口語化轉正式（限定已知星曜/宮位名稱）
            (rf'這個({star_names})星', r'\1星'),
            (rf'那個({gong_names})宮', r'\1宮'),
        ]

        corrected_text = text
        for pattern, replacement in corrections:
            corrected_text = re.sub(pattern, replacement, corrected_text)

        return corrected_text

    def _chinese_to_arabic(self, chinese_num: str) -> str:
        num_map = {
            '十二': '12', '十一': '11', '十': '10',
            '一': '1', '二': '2', '三': '3', '四': '4', '五': '5',
            '六': '6', '七': '7', '八': '8', '九': '9',
        }
        # 先嘗試完整匹配
        if chinese_num in num_map:
            return num_map[chinese_num]
        # 處理十幾的情況（如十三、十四）
        if chinese_num.startswith('十') and len(chinese_num) == 2:
            ones = num_map.get(chinese_num[1], '')
            if ones:
                return f'1{ones}'
        return chinese_num
    
    
    
    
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

    def _get_pinyin_key(self, text: str) -> str:
        """將中文文本轉換為拼音字串（不含聲調），作為比對 key"""
        result = pinyin(text, style=Style.NORMAL, errors='ignore')
        return ' '.join(p[0] for p in result)

    def _build_pinyin_index(self) -> Dict[str, str]:
        """建立術語拼音索引：{pinyin_key: correct_term}"""
        index = {}
        for correct_term in self.common_mistakes.keys():
            py_key = self._get_pinyin_key(correct_term)
            index[py_key] = correct_term
        return index

    def _get_known_variants(self) -> Set[str]:
        """取得所有已知的錯誤變體集合"""
        variants = set()
        for correct_term, wrong_list in self.common_mistakes.items():
            variants.add(correct_term)
            for w in wrong_list:
                variants.add(w)
        return variants

    def _discover_pinyin_variants(self, text: str) -> Dict:
        """
        用拼音比對掃描文本，找出音同字不同的未知變體。
        回傳包含建議和摘要的 dict。
        """
        pinyin_index = self._build_pinyin_index()
        known_words = self._get_known_variants()

        # 收集所有術語長度
        term_lengths = sorted(set(len(t) for t in self.common_mistakes.keys()), reverse=True)

        suggestions = []
        seen_candidates = set()
        total_scanned = 0

        for length in term_lengths:
            for i in range(len(text) - length + 1):
                candidate = text[i:i + length]

                # 跳過含非中文字元的候選詞
                if not re.match(r'^[\u4e00-\u9fff\u3400-\u4dbf]+$', candidate):
                    continue

                total_scanned += 1

                # 跳過已知的正確術語和錯誤變體
                if candidate in known_words:
                    continue

                # 避免重複
                if candidate in seen_candidates:
                    continue
                seen_candidates.add(candidate)

                # 拼音比對
                candidate_pinyin = self._get_pinyin_key(candidate)
                if candidate_pinyin in pinyin_index:
                    correct_term = pinyin_index[candidate_pinyin]
                    # 確認不是同一個詞
                    if candidate != correct_term:
                        # 擷取上下文
                        ctx_start = max(0, i - 10)
                        ctx_end = min(len(text), i + length + 10)
                        context = text[ctx_start:ctx_end]

                        suggestions.append({
                            'unknown_word': candidate,
                            'suggested_term': correct_term,
                            'pinyin': candidate_pinyin,
                            'context': f'...{context}...'
                        })

        return {
            'pinyin_suggestions': suggestions,
            'summary': {
                'total_candidates_scanned': total_scanned,
                'matches_found': len(suggestions)
            }
        }

    def _save_pinyin_suggestions(self, report: Dict, base_name: str) -> None:
        """保存拼音比對建議報告"""
        stats_dir = f"{self.course_dir}/output/statistics"
        Path(stats_dir).mkdir(parents=True, exist_ok=True)

        # JSON 報告
        json_file = f"{stats_dir}/{base_name}_pinyin_suggestions.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # 可讀摘要
        summary_file = f"{stats_dir}/{base_name}_pinyin_suggestions.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("拼音比對：未知變體建議報告\n")
            f.write("=" * 30 + "\n")
            summary = report['summary']
            f.write(f"掃描候選詞數: {summary['total_candidates_scanned']}\n")
            f.write(f"發現匹配數: {summary['matches_found']}\n\n")

            if report['pinyin_suggestions']:
                f.write("建議新增到 keywords.json 的變體:\n")
                for s in report['pinyin_suggestions']:
                    f.write(f"  \"{s['unknown_word']}\" → \"{s['suggested_term']}\" "
                            f"(拼音: {s['pinyin']})\n")
                    f.write(f"    上下文: {s['context']}\n")
            else:
                f.write("未發現新的未知變體。\n")

        logger.info(f"拼音比對報告已保存: {json_file} 和 {summary_file}")
    
