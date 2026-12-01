from backend.core.logger import configure_logging, get_logger

# import logging
# logging.basicConfig(level=logging.INFO)   # 给 root 装 handler + 设级别
#
# testlog = logging.getLogger("loger")
#
# testlog.info("123")
# test_logger.py（项目根目录）





if __name__ == '__main__':
    configure_logging()  # 全局配置一次
    log = get_logger("demo")
    log.info("user.login", user_id="u1", role="student")
    log.warning("cache.miss", key="abc")