
import os, logging
from datetime import datetime
from typing import Optional

from base.config import Config

# todo 1. 日志目录
LOG_ROOT = Config.LOG_DIR
# 确保日志目录存在
os.makedirs(LOG_ROOT, exist_ok=True)

# todo 2. 日志的格式
log_format = "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d:%(funcName)s - %(message)s"
DEFAULT_LOG_FORMAT = logging.Formatter(
    fmt=log_format, # 日志格式
    datefmt="%Y-%m-%d %H:%M:%S" # asctime具体时间格式
)
"""
%(asctime)s      时间
%(name)s         Logger 名称
%(levelname)s    日志级别 INFO/WARNING/ERROR
%(module)s       模块名（py 文件名，不带后缀）
%(funcName)s     函数名
%(filename)s     文件名
%(lineno)d       行号
%(message)s      日志内容
"""

# 日志对象
def get_logger(
        name: str = 'Edu RAG',
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG,
        log_file: Optional[str] = None,
    ) -> logging.Logger:
    # todo 3. 日志基础配置
    logger = logging.getLogger(name) # 设置日志名字
    logger.setLevel(logging.DEBUG) # 设置日志最低级别

    # TODO 4. 确保全局只有一个日志对象
    if logger.handlers:
        return logger

    # todo 5. 配置控制台日志
    console_handler = logging.StreamHandler()
    # 设置控制台输出日志的级别
    console_handler.setLevel(console_level)
    # 设置控制台输出日志的格式
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)
    # 添加到日志对象中
    logger.addHandler(console_handler)

    # todo 6. 配置日志文件对象
    if not log_file:
        log_file = os.path.join(
            LOG_ROOT,
            f'{datetime.now().strftime("%Y%m%d")}.log'
        )
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)
    logger.addHandler(file_handler)

    return logger

# todo 7. 创建日志对象（全局唯一）
logger = get_logger(
    console_level=Config.LOG_CONSOLE_LEVEL, # 终端输出的日志级别
    file_level=Config.LOG_FILE_LEVEL, # 文件输出的日志级别
)


if __name__ == '__main__':
    logger.debug('hello world')
    logger.info('hello world')
    logger.warning('hello world')
    logger.error('hello world')
    logger.critical('hello world')