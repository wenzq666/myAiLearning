# LLM 解耦重构说明文档

## 一、耦合的情况（重构前）

### 1.1 原始代码结构

重构前，云上 LLM（通义千问）的实例化逻辑**写死在** `StrategySelector` 类内部：

```python
# rag_qa/core/strategy_selector.py（重构前）
from langchain_community.chat_models.tongyi import ChatTongyi
from base import logger, Config

class StrategySelector:
    def __init__(self):
        # LLM 在这里被创建
        self.llm = ChatTongyi(
            api_key=Config.DASHSCOPE_API_KEY,
            model=Config.LLM_MODEL,
            temperature=0.1,
        )
        self.prompt_template = self._get_strategy_prompt()
```

而 `RAGSystem` 作为整个 RAG 流程的主控类，它也需要使用 LLM，但获取方式是**从 StrategySelector 身上"借"**：

```python
# rag_qa/core/rag_system.py（重构前）
class RAGSystem:
    def __init__(self):
        self.strategy_selector = StrategySelector()
        # 通过 strategy_selector 间接拿到 LLM
        self.llm = self.strategy_selector.llm
```

### 1.2 耦合关系图

```
┌─────────────────────────────────────────┐
│           StrategySelector              │
│                                         │
│  ┌───────────────────────────────┐      │
│  │  ChatTongyi (LLM实例)         │ ← 创建者 │
│  └───────────────────────────────┘      │
└──────────────────┬──────────────────────┘
                   │
                   │ self.strategy_selector.llm（间接引用）
                   ▼
┌─────────────────────────────────────────┐
│              RAGSystem                  │
│                                         │
│  self.llm = self.strategy_selector.llm  │ ← 借用者 │
└─────────────────────────────────────────┘
```

**一句话总结：** LLM 的"户口"挂在 StrategySelector 名下，RAGSystem 想用还得找它借。

---

## 二、耦合的坏处

### 2.1 职责不清（违反单一职责原则）

`StrategySelector` 的本职工作是**根据用户问题选择检索策略**（直接检索/子查询/HyDE/回溯），但它额外承担了"创建和管理 LLM 实例"的责任。

打个比方：策略选择器相当于一个"前台接待"，结果它还得兼职管"公司服务器的开机和维护"——这不是它该干的事。

### 2.2 语义别扭（间接引用）

`RAGSystem` 获取 LLM 的代码是：

```python
self.llm = self.strategy_selector.llm
```

读起来的意思是："我找一个**策略选择器**，从它身上拿一个**大模型**"。这在语义上完全不通顺——策略选择器和大模型是两个不同的概念，不应该存在这种"寄生"关系。

### 2.3 扩展困难

如果将来有其他模块也需要用 LLM（比如：摘要生成模块、翻译模块、多轮对话模块），难道每个模块都要：
- 要么自己再 `new` 一个 `ChatTongyi`？→ 重复代码，且可能创建多个实例浪费资源
- 要么去 `StrategySelector` 里拿？→ 依赖关系越来越乱

### 2.4 修改风险集中

如果要换模型（比如从 `qwen3.7-max` 换成 `qwen-max`），或者改参数（比如调 `temperature`），必须去 `StrategySelector` 里改。一个"策略选择"的类，却成了全局 LLM 配置的"命门"，改起来心里没底。

### 2.5 测试不便

想单独测试 `RAGSystem` 的 LLM 调用逻辑时，必须先实例化一个完整的 `StrategySelector`（包括加载它的提示词模板等），增加了不必要的依赖和开销。

---

## 三、解耦的详细修改方案

### 3.1 核心思路

新建一个独立的 `llm_provider.py` 模块，作为 LLM 的**唯一创建点和统一出口**。所有需要 LLM 的模块，都通过调用 `get_llm()` 来获取，不再自己创建，也不再从别人身上借。

### 3.2 具体修改步骤

#### 步骤1：新建 `rag_qa/core/llm_provider.py`

```python
from langchain_community.chat_models.tongyi import ChatTongyi
from base import logger, Config

# 全局单例：保证整个项目只创建一个LLM对象
_llm_instance = None


def get_llm():
    """获取云上LLM大模型对象(单例模式, 全局只创建一次)
    :return: ChatTongyi 大模型对象
    """
    global _llm_instance  # 声明要修改使用全局变量 _llm_instance
    # 如果全局变量 _llm_instance 为 None，则创建一个
    if _llm_instance is None:
        # 创建一个ChatTongyi对象
        _llm_instance = ChatTongyi(
            api_key=Config.DASHSCOPE_API_KEY,
            model=Config.LLM_MODEL,
            temperature=0.1,
        )
        logger.info(f'LLM实例已创建: model={Config.LLM_MODEL}')
    return _llm_instance
```

**设计要点：**
- 使用**单例模式**：第一次调用时创建对象，后续调用直接返回同一个对象
- 所有 LLM 配置（API Key、模型名、温度参数）集中在这一个文件管理

#### 步骤2：修改 `rag_qa/core/strategy_selector.py`

| 修改位置 | 修改前 | 修改后 |
|---------|--------|--------|
| import 区域 | `from langchain_community.chat_models.tongyi import ChatTongyi` | `from rag_qa.core.llm_provider import get_llm` |
| `__init__` 方法 | 手动创建 `ChatTongyi(...)` (5行) | `self.llm = get_llm()` (1行) |

修改后的 `__init__`：

```python
def __init__(self):
    # 大模型对象(从llm_provider统一获取)
    self.llm = get_llm()
    # 提示词模板：用于生成策略选择问题
    self.prompt_template = self._get_strategy_prompt()
```

#### 步骤3：修改 `rag_qa/core/rag_system.py`

| 修改位置 | 修改前 | 修改后 |
|---------|--------|--------|
| import 区域 | 无 llm_provider 导入 | 新增 `from rag_qa.core.llm_provider import get_llm` |
| `__init__` 中获取 LLM | `self.llm = self.strategy_selector.llm` | `self.llm = get_llm()` |

修改后的 `__init__`（关键部分）：

```python
def __init__(self):
    self.vector_store = VectorStore()
    self.rag_prompt = RAGPrompts.rag_prompt()
    self.query_classifier = QueryClassifier(new_model_path=Config.BERT_QUERY_PATH)
    self.strategy_selector = StrategySelector()
    # 大模型对象，用于:
    #   生成简化问题 子查询问题 假设答案 直接回答
    self.llm = get_llm()
```

#### 未修改的文件

`rag_qa/classify_data/generate_classify_data.py` 是离线数据生成脚本，使用原生 OpenAI SDK 调用 `qwen-plus` 模型，与线上 RAG 服务无关，保持不动。

### 3.3 解耦后的调用关系图

```
┌────────────────────────────────┐
│       llm_provider.py          │
│                                │
│  get_llm() → ChatTongyi 单例   │ ← 唯一创建点
└───────┬──────────────┬─────────┘
        │              │
        ▼              ▼
┌──────────────┐  ┌──────────────┐
│ Strategy     │  │ RAGSystem    │
│ Selector     │  │              │
│              │  │              │
│ get_llm()    │  │ get_llm()    │  ← 统一获取方式
└──────────────┘  └──────────────┘
```

---

## 四、解耦后的好处

### 4.1 职责清晰

| 模块 | 职责 |
|------|------|
| `llm_provider.py` | 专门负责 LLM 的创建和生命周期管理 |
| `strategy_selector.py` | 只负责选择检索策略 |
| `rag_system.py` | 只负责编排 RAG 全流程 |

每个模块只干自己该干的事，互不越界。

### 4.2 统一入口，一处修改全局生效

将来需要：
- 换模型（如 `qwen3.7-max` → `qwen-max`）
- 调参数（如 `temperature`）
- 换供应商（如从通义千问换成其他）

**只需要改 `llm_provider.py` 这一个文件**，所有使用 LLM 的模块自动生效。

### 4.3 单例保证，避免资源浪费

全局只有一个 LLM 对象实例。无论多少个模块调用 `get_llm()`，拿到的都是同一个对象，不会重复创建、重复建立连接。

### 4.4 扩展方便

将来新增任何需要 LLM 的模块（摘要、翻译、多轮对话等），只需要：

```python
from rag_qa.core.llm_provider import get_llm

llm = get_llm()  # 一行搞定
```

不需要关心 LLM 是怎么创建的、配置在哪里、用的什么模型。

### 4.5 测试更简单

- 测试 `StrategySelector` 时，不再需要关心 LLM 的创建细节
- 想 mock LLM 时，只需要 patch `llm_provider.get_llm` 一个入口即可
- `RAGSystem` 不再依赖 `StrategySelector` 的内部属性，依赖关系更干净

### 4.6 语义通顺

```python
# 改前（别扭）：从策略选择器身上借大模型
self.llm = self.strategy_selector.llm

# 改后（自然）：从统一提供者获取大模型
self.llm = get_llm()
```

代码即文档，一看就懂。

---

## 五、涉及文件清单

| 文件路径 | 操作 |
|---------|------|
| `rag_qa/core/llm_provider.py` | **新建** |
| `rag_qa/core/strategy_selector.py` | 修改（import + `__init__`） |
| `rag_qa/core/rag_system.py` | 修改（import + `__init__`） |
| `rag_qa/classify_data/generate_classify_data.py` | **未动**（离线脚本，独立） |
