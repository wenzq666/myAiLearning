from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt


class State(TypedDict):
    value: int

def node_a(state: State) -> State:
    print("▶️ 执行 node_a")
    return {"value": state["value"] + 1}


def node_b(state: State) -> State:
    print("▶️ 执行 node_b")
    return {"value": state["value"] + 1}

def node_b_1(state: State) -> State:
    print("▶️ 执行 node_b_1")
    interrupt({})
    return {"value": state["value"]+1}

def node_c(state: State) -> State:
    print("▶️ 执行 node_c")
    return {"value": state["value"] +1}

# 构建图
builder = StateGraph(State)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("node_b_1", node_b_1)
builder.add_node("node_c", node_c)

builder.add_edge(START, "node_a")
builder.add_edge("node_a", "node_b")
builder.add_edge("node_b", "node_b_1")
builder.add_edge("node_b_1", "node_c")
builder.add_edge("node_c", END)

# 创建检查点存储器（必须）
checkpointer = MemorySaver()

# 在 node_b 执行前暂停
graph = builder.compile(
    checkpointer=checkpointer
)
# graph = builder.compile(
#     checkpointer=checkpointer,
#     interrupt_before=["node_c"]
# )



# 使用唯一 thread_id
config = {"configurable": {"thread_id": "test-1"}}

# 首次调用，会执行到 node_b 前暂停
result = graph.invoke({"value": 10}, config=config)
print("首次调用结果:", result)   # 注意：结果可能不完整，因为中断了
print("当前状态:", graph.get_state(config).values)
print("下一个节点:", graph.get_state(config).next)



# 恢复执行，从 node_b 继续
print("******开始恢复*********")
from langgraph.types import Command
#在节点中interrupt这种方式恢复的时候，Command中resume需要有值，不能是空，
#如果是interrupt_before=["node_c"]这种方式就不需要
# result = graph.invoke(Command(resume={"a":2}), config=config)
result = graph.invoke(Command(resume=""), config=config)
# result = graph.invoke(None, config=config)
print("恢复后最终结果:", result)