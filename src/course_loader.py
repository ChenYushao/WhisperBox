import importlib.util
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_course_module(course_name: str, module_name: str):
    """動態載入 courses/<course_name>/<module_name>.py，不存在則回傳 None。"""
    module_path = Path(f"courses/{course_name}/{module_name}.py")
    if not module_path.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location(
            f"courses.{course_name}.{module_name}", module_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as e:
        logger.warning("載入課程模組失敗 %s: %s", module_path, e)
        return None
    logger.debug("已載入課程模組: %s", module_path)
    return module
