"""为整个工程项目提供统一的绝对路径
"""

import os


def get_project_root():
    """获取工程根目录
    无论脚本在哪个目录运行，都能返回正确的根目录
    原理：基于当前文件的绝对路径，向上推导到工程根目录
    """
    # 当前文件（path_utils.py）的绝对路径
    current_file = os.path.abspath(__file__)
    # print(current_file)
    # 当前文件所在目录（base/）
    current_dir = os.path.dirname(current_file)
    # print(current_dir)
    project_root = os.path.dirname(current_dir)
    # print(project_root)
    return project_root


def get_abs_path(relative_path):
    """
    将工程内的相对路径转为绝对路径（统一路径基准）
    :param relative_path: 相对于工程根目录的路径，如 "base/config.py"
    :return: 绝对路径
    """
    project_root = get_project_root()
    # print(project_root)
    # 拼接绝对路径
    abs_path = os.path.join(project_root, relative_path)
    # print(abs_path)
    return abs_path


if __name__ == '__main__':
    get_project_root()
    print(get_abs_path(relative_path='main.py'))
    print(get_abs_path(relative_path='static\index.html'))
