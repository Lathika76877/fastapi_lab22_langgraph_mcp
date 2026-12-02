import asyncio
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERVER_SCRIPT = os.path.join(PROJECT_ROOT, "mcp_server", "server.py")


async def run_mcp_client_verification() -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
        env={
            **os.environ,
            "PYTHONPATH": PROJECT_ROOT,
            "DATABASE_URL": os.getenv(
                "DATABASE_URL",
                "postgresql://admin:secret@localhost:5432/team_db",
            ),
        },
    )

    print("1. Connecting to Enterprise MCP Server via stdio...")
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # Perform MCP protocol initialization handshake
            init_result = await session.initialize()
            print(f"   Connected to: {init_result.serverInfo.name} (v{init_result.serverInfo.version})\n")

            # 2. Discover Tools, Resources & Prompts
            tools_resp = await session.list_tools()
            print(f"2. Discovered Tools ({len(tools_resp.tools)}):")
            for t in tools_resp.tools:
                print(f"   - {t.name}: {t.description.splitlines()[0]}")

            resources_resp = await session.list_resources()
            print(f"\n3. Discovered Resources ({len(resources_resp.resources)}):")
            for r in resources_resp.resources:
                print(f"   - {r.uri}: {r.name}")

            prompts_resp = await session.list_prompts()
            print(f"\n4. Discovered Prompts ({len(prompts_resp.prompts)}):")
            for p in prompts_resp.prompts:
                print(f"   - {p.name}")

            # 3. Invoke Each Exposed MCP Tool
            print("\n5. Executing MCP Tool Calls:")

            user_res = await session.call_tool(
                "postgres_user_lookup", arguments={"active_only": True}
            )
            print(f"\n   [postgres_user_lookup] ->\n{user_res.content[0].text}")

            fin_res = await session.call_tool(
                "finance_calculator",
                arguments={"operation": "roi", "initial_value": 25000, "final_value": 38500},
            )
            print(f"\n   [finance_calculator] ->\n{fin_res.content[0].text}")

            rag_res = await session.call_tool(
                "search_knowledge_base",
                arguments={"query": "authentication and token expiration", "top_k": 2},
            )
            print(f"\n   [search_knowledge_base] ->\n{rag_res.content[0].text}")

            # 4. Read an MCP Resource
            summary_res = await session.read_resource("enterprise://platform/summary")
            print(f"\n6. Reading MCP Resource (enterprise://platform/summary) ->\n{summary_res.contents[0].text}")


if __name__ == "__main__":
    asyncio.run(run_mcp_client_verification())
