"""
Logging utility functions.
"""

import logging
import sys
from typing import Optional

from .basic import get_global_rank, get_local_rank, get_world_size


def get_logger(name: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False # 修复: 禁用日志传播，防止日志被父级 logger 重复处理

    if not logger.handlers:  # 只看自身，避免祖先影响
        h = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] "
            + (f"[Rank:{get_global_rank()}]" if get_world_size() > 1 else "")
            + (f"[LocalRank:{get_local_rank()}]" if get_world_size() > 1 else "")
            + "[%(pathname)s:%(lineno)d][%(threadName).12s][%(name)s][%(levelname).5s] %(message)s"
        )
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_logger_old(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger.
    """
    logger = logging.getLogger(name)
    if logger.hasHandlers():
        return logger

    # 修复: 禁用日志传播，防止日志被父级 logger 重复处理
    logger.propagate = False

    _default_handler = logging.StreamHandler(sys.stdout)
    _default_handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] "
            + (f"[Rank:{get_global_rank()}]" if get_world_size() > 1 else "")
            + (f"[LocalRank:{get_local_rank()}]" if get_world_size() > 1 else "")
            + "[%(pathname)s:%(lineno)d][%(threadName).12s][%(name)s][%(levelname).5s] %(message)s"
        )
    )

    logger.addHandler(_default_handler)
    logger.setLevel(logging.INFO)
    return logger
