
from .config import Config # 全局唯一配置对象
from .logger import logger # 全局唯一日志对象
from .path_tools import get_abs_path # 获取绝对经方法
from .path_tools import get_project_root # 获取项目绝对路径方法

''' 统一导出模式
在项目中其他文件里，直接可以这样写⬇️
from base import Config
好处是：
1. 包内文件代码随便改，只要改自己的__init__.py就可以了
2. 项目中其他代码无须做任何改变、不受任何影响
'''

__all__ = [
    'Config',
    'logger',
    'get_abs_path',
    'get_project_root'
]
