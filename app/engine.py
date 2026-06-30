from __future__ import annotations

import logging
import threading
from typing import Any

from .config import settings

log = logging.getLogger("ppocr-docscan.engine")

_engine: Any | None = None
_lock = threading.Lock()


def build_engine() -> Any:
    from paddleocr import PPStructureV3

    kwargs = dict(
        engine=settings.engine,
        device=settings.device,
        lang=settings.lang,
        text_detection_model_name=settings.text_det_model,
        text_recognition_model_name=settings.text_rec_model,
        use_formula_recognition=settings.use_formula_recognition,
        use_doc_orientation_classify=settings.use_doc_orientation_classify,
        use_doc_unwarping=settings.use_doc_unwarping,
        use_textline_orientation=settings.use_textline_orientation,
        use_table_recognition=settings.use_table_recognition,
        use_chart_recognition=settings.use_chart_recognition,
        use_seal_recognition=settings.use_seal_recognition,
        use_region_detection=settings.use_region_detection,
    )
    if settings.text_det_limit_side_len > 0:
        kwargs["text_det_limit_side_len"] = settings.text_det_limit_side_len
    log.info(
        "Loading PP-StructureV3 | engine=%s device=%s tier=%s lang=%s "
        "table=%s chart=%s seal=%s region=%s doc_ori=%s pdf_scale=%.2f",
        settings.engine, settings.device, settings.model_tier, settings.lang,
        settings.use_table_recognition, settings.use_chart_recognition,
        settings.use_seal_recognition, settings.use_region_detection,
        settings.use_doc_orientation_classify, settings.pdf_render_scale,
    )
    return PPStructureV3(**kwargs)


def get_engine() -> Any:
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                _engine = build_engine()
    return _engine
