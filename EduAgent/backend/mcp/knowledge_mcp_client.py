import asyncio, sys
sys.path.insert(0, ".")

from backend.mcp.client import call_mcp_tool, list_mcp_tools

async def main():
    base = "http://127.0.0.1:8088/kb"
    print("已注册工具：", [t["name"] for t in await list_mcp_tools(base)])
    result = await call_mcp_tool(base, "search_knowledge_base", {"query":'牛来',"tenant_id":'tenant_default',"course_id":'A001'})
    print("search_knowledge_base==>", result)

asyncio.run(main())