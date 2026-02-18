import re
import json
from pathlib import Path
from typing import Dict, List
import logging
from datetime import datetime
from pypinyin import pinyin, Style
from .config import config
from .course_loader import load_course_module
from .text_utils import to_traditional

logger = logging.getLogger(__name__)

class PostProcessor:
    def __init__(self, course_name: str):
        self.course_name = course_name
        self.course_config = config.get_course_config(course_name)
        self.course_dir = f"courses/{course_name}"

        self._course_post_processing = load_course_module(course_name, 'post_processing')
        self._keywords_data = self._load_keywords_data()
        self.common_mistakes = self._keywords_data.get('common_mistakes', {})
        self.regex_corrections = self._load_regex_corrections()
        self.terminology_map = self._load_terminology_map()

        # 拼音比對用的快取（從 common_mistakes 衍生，只需算一次）
        self._pinyin_index = None
        self._known_variants = None

        # 初始化術語統計追蹤
        self.key_usage_stats = self._initialize_key_stats()

    def _s2t_convert(self, text: str) -> str:
        """使用 OpenCC 將簡體轉為臺灣繁體（先統一轉簡體再轉繁體，避免簡繁混雜時詞組辭典失效）"""
        return to_traditional(text)

    def _load_keywords_data(self) -> Dict:
        """載入完整的 keywords.json 資料"""
        keywords_file = self.course_config.get('keywords_file')
        if not keywords_file:
            logger.info("此課程未配置 keywords.json，跳過術語校正")
            return {}
        if not Path(keywords_file).exists():
            logger.warning("關鍵字檔案不存在: %s", keywords_file)
            return {}
        if not keywords_file.endswith('.json'):
            logger.warning("不支援的關鍵字檔案格式: %s（僅支援 .json）", keywords_file)
            return {}
        try:
            with open(keywords_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            cm = data.get('common_mistakes', {})
            rc = data.get('regex_corrections', {})
            logger.info("從外部檔案載入 %d 個精確映射、%d 個 regex 規則", len(cm), len(rc))
            return data
        except Exception as e:
            logger.error("載入關鍵字檔案失敗: %s", e)
            return {}

    def _load_regex_corrections(self) -> List[tuple]:
        """
        載入 regex_corrections，編譯為 (compiled_pattern, replacement) 列表。
        按 replacement 字數降序排列（長詞優先）。
        """
        raw = self._keywords_data.get('regex_corrections', {})
        compiled = []
        for correct_term, pattern_str in raw.items():
            try:
                compiled.append((re.compile(pattern_str), correct_term))
            except re.error as e:
                logger.error("regex 編譯失敗 [%s]: %s — %s", correct_term, pattern_str, e)
        compiled.sort(key=lambda x: len(x[1]), reverse=True)
        return compiled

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

        logger.info("初始化了 %d 個術語 key 的統計結構", len(key_stats))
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
            # 合併所有文字段落
            plain_text = ''.join(segment.strip() for segment in segments if segment.strip())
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
            else:
                if not self._ends_with_punctuation(text):
                    text += '。'

            processed_segments.append(text)

        # 合併所有段落，適當添加換行
        result = self._combine_segments(processed_segments)

        logger.info("基於時間戳處理了 %d 個語音段落", len(segments))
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
            logger.info("開始後處理: %s", input_file)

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

            # 3. 簡體轉繁體（OpenCC s2tw）
            processed_text = self._s2t_convert(processed_text)
            logger.info("已執行簡體轉繁體（OpenCC s2tw）")

            # 4. Regex 術語校正（組合型變體）
            if self.regex_corrections:
                processed_text = self._regex_correct_terminology(processed_text)

            # 5. 精確術語校正
            if self.course_config.get('terminology_correction', True):
                processed_text = self._correct_terminology(processed_text)

            # 6. 課程專屬 pattern corrections
            processed_text = self._pattern_corrections(processed_text)

            # 7. 最終格式化
            processed_text = self._format_text(processed_text)

            # 儲存處理結果
            base_name = input_path.stem
            processed_dir = f"{self.course_dir}/output/processed"
            Path(processed_dir).mkdir(parents=True, exist_ok=True)

            # 儲存 TXT
            output_file = f"{processed_dir}/{base_name}.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(processed_text)

            # 儲存校正後的 JSON（保留 segment 結構，text 已校正）
            if is_json_format and json_data.get('segments'):
                processed_json_data = dict(json_data)
                processed_json_data['text'] = processed_text
                processed_segments = []
                for seg in json_data['segments']:
                    new_seg = dict(seg)
                    seg_text = seg.get('text', '').strip()
                    if seg_text:
                        seg_text = self._basic_cleanup(seg_text)
                        seg_text = self._s2t_convert(seg_text)
                        if self.regex_corrections:
                            seg_text = self._regex_correct_terminology(seg_text)
                        if self.course_config.get('terminology_correction', True):
                            seg_text = self._correct_terminology(seg_text)
                        seg_text = self._pattern_corrections(seg_text)
                        new_seg['text'] = seg_text
                    processed_segments.append(new_seg)
                processed_json_data['segments'] = processed_segments
                json_output_file = f"{processed_dir}/{base_name}.json"
                with open(json_output_file, 'w', encoding='utf-8') as f:
                    json.dump(processed_json_data, f, ensure_ascii=False, indent=2)
                logger.info("已輸出校正後 JSON: %s", json_output_file)

            # 拼音比對自動發現未知變體
            if self.course_config.get('pinyin_discovery', False):
                pinyin_report = self._discover_pinyin_variants(processed_text)
                self._save_pinyin_suggestions(pinyin_report, base_name)
                matches = pinyin_report['summary']['matches_found']
                logger.info("拼音比對 - 發現 %d 個潛在未知變體", matches)

            # 生成並保存術語使用統計
            if self.course_config.get('terminology_correction', True):
                stats_report = self._generate_key_usage_stats()
                self._save_key_usage_stats(stats_report, base_name)

                # 記錄統計摘要到日誌
                summary = stats_report['summary']
                logger.info("術語統計 - 總計: %d, 已使用: %d (%s), 未使用: %d, 替換次數: %d",
                            summary['total_keys'], summary['used_keys'],
                            summary['usage_rate'], summary['unused_keys'],
                            summary['total_replacements'])

            logger.info("後處理完成: %s", output_file)
            return output_file

        except Exception as e:
            logger.error("後處理失敗 %s: %s", input_file, e)
            raise

    def _basic_cleanup(self, text: str) -> str:
        # 移除多餘的空白，但保留換行符
        text = re.sub(r'[^\S\n]+', ' ', text)  # 壓縮空格但保留換行
        text = re.sub(r'\n\n+', '\n\n', text)  # 清理多餘的連續換行

        # 移除非中英文字符的幻覺（韓文、日文假名等）
        if self.course_config.get('strip_foreign_scripts', True):
            text = re.sub(r'[\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]+', '', text)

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
            old_text = corrected_text
            corrected_text = corrected_text.replace(wrong_term, correct_term)
            if corrected_text is old_text:  # replace 未匹配時回傳同一物件
                continue

            # 透過長度差推算替換次數，避免額外掃描
            len_diff = len(correct_term) - len(wrong_term)
            if len_diff != 0:
                occurrence_count = (len(corrected_text) - len(old_text)) // len_diff
            else:
                # 等長替換（罕見），需回溯計算
                occurrence_count = old_text.count(wrong_term)

            replacement_count += occurrence_count

            # 更新統計資料
            if correct_term in self.key_usage_stats:
                self.key_usage_stats[correct_term]['total_usage'] += occurrence_count
                self.key_usage_stats[correct_term]['variant_usage'][wrong_term] += occurrence_count

            logger.debug("術語校正: %s → %s (%d 次)",
                         wrong_term, correct_term, occurrence_count)

        if replacement_count > 0:
            logger.info("完成術語校正，共替換 %d 個術語", replacement_count)

        return corrected_text

    def _regex_correct_terminology(self, text: str) -> str:
        """使用正則表達式進行術語校正（處理組合型變體）"""
        corrected_text = text
        total_count = 0

        for pattern, correct_term in self.regex_corrections:
            corrected_text, count = pattern.subn(correct_term, corrected_text)
            if count > 0:
                total_count += count
                logger.debug("Regex 校正: %s → %s (%d 次)",
                             pattern.pattern, correct_term, count)

        if total_count > 0:
            logger.info("完成 regex 術語校正，共替換 %d 處", total_count)

        return corrected_text

    def _pattern_corrections(self, text: str) -> str:
        """載入並執行課程專屬的 pattern corrections。"""
        if self._course_post_processing and hasattr(self._course_post_processing, 'pattern_corrections'):
            return self._course_post_processing.pattern_corrections(text)
        return text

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
                'usage_rate': "%.1f%%" % usage_rate,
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
            f.write("處理時間: %s\n" % stats_report['timestamp'])
            f.write("檔案: %s\n\n" % base_name)

            # 摘要統計
            summary = stats_report['summary']
            f.write("摘要統計:\n")
            f.write("- 總術語數: %d\n" % summary['total_keys'])
            f.write("- 已使用術語: %d (%s)\n" % (summary['used_keys'], summary['usage_rate']))
            f.write("- 未使用術語: %d (%.1f%%)\n" % (
                summary['unused_keys'], 100 - float(summary['usage_rate'][:-1])))
            f.write("- 總替換次數: %d\n\n" % summary['total_replacements'])

            # 最常使用的術語
            if stats_report['used_keys']:
                f.write("最常被校正的術語 (Top 10):\n")
                for i, (key, count) in enumerate(list(stats_report['used_keys'].items())[:10], 1):
                    f.write("%2d. %s: %d 次替換\n" % (i, key, count))
                f.write("\n")

            # 未使用的術語列表
            if stats_report['unused_keys']:
                f.write("從未被使用的術語 Keys:\n")
                for unused_key in stats_report['unused_keys']:
                    # 顯示該 key 對應的錯誤變體
                    variants = list(self.common_mistakes.get(unused_key, []))
                    variants_str = ", ".join(variants) if variants else "無變體"
                    f.write("- %s (錯誤變體: %s)\n" % (unused_key, variants_str))

        logger.info("術語統計報告已保存: %s 和 %s", json_file, summary_file)

    def _get_pinyin_key(self, text: str) -> str:
        """將中文文本轉換為拼音字串（不含聲調），作為比對 key"""
        result = pinyin(text, style=Style.NORMAL, errors='ignore')
        return ' '.join(p[0] for p in result)

    def _build_pinyin_index(self) -> Dict[str, str]:
        """建立術語拼音索引：{pinyin_key: correct_term}（快取）"""
        if self._pinyin_index is None:
            index = {}
            for correct_term in self.common_mistakes.keys():
                py_key = self._get_pinyin_key(correct_term)
                index[py_key] = correct_term
            self._pinyin_index = index
        return self._pinyin_index

    def _get_known_variants(self) -> set:
        """取得所有已知的錯誤變體集合（快取）"""
        if self._known_variants is None:
            variants = set()
            for correct_term, wrong_list in self.common_mistakes.items():
                variants.add(correct_term)
                for w in wrong_list:
                    variants.add(w)
            self._known_variants = variants
        return self._known_variants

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
                            'context': '...%s...' % context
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
            f.write("掃描候選詞數: %d\n" % summary['total_candidates_scanned'])
            f.write("發現匹配數: %d\n\n" % summary['matches_found'])

            if report['pinyin_suggestions']:
                f.write("建議新增到 keywords.json 的變體:\n")
                for s in report['pinyin_suggestions']:
                    f.write("  \"%s\" → \"%s\" (拼音: %s)\n" % (
                        s['unknown_word'], s['suggested_term'], s['pinyin']))
                    f.write("    上下文: %s\n" % s['context'])
            else:
                f.write("未發現新的未知變體。\n")

        logger.info("拼音比對報告已保存: %s 和 %s", json_file, summary_file)
