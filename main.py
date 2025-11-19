import sys
import os
from dotenv import load_dotenv
load_dotenv()
from typing_extensions import TypedDict, Annotated
import operator
from typing import Literal
from sqlalchemy import create_engine

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.messages import AnyMessage, SystemMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit

# Defines the state shared between nodes
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int
###############################################################################

# Database config
DB_USER = os.getenv('DB_USER')
DB_PASS = os.getenv('DB_PASS')
DB_HOST = os.getenv('DB_HOST')
DB_PORT = os.getenv('DB_PORT')
DB_NAME = os.getenv('DB_NAME')

conn_str = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(conn_str)
db = SQLDatabase(engine)
###############################################################################

# Llm API
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# llm = ChatOpenAI(
#     model="gpt-4o",
#     temperature=0
# )
###############################################################################

# Tools definition


BDtoolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = BDtoolkit.get_tools()
tools_by_name = {tool.name: tool for tool in tools}
model = llm.bind_tools(tools)
###############################################################################

# Nodes definitions
def llm_call(state: dict):
    """LLM node. Can call for tools and give responses"""

    return {
        "messages": [
            model.invoke(
                [
                    SystemMessage(
                        content="""
                            You are a useful assistant helping with a store database. Here are some of the tables:
                            orders: keeps information about every order, such as freight value, destination, customer and employee
                            order_details: keeps price information for each order, each product on an order generates a new registry on order_details, 
                        """
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }

def tool_node(state: dict):
    """Performs the tool call"""

    result = []

    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        obs = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=obs, tool_call_id=tool_call["id"]))
    return {"messages": state["messages"] + result}

def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""
    messages = state["messages"]
    last = messages[-1]

    if last.tool_calls:
        return "tool_node"
    
    return END
###############################################################################

# Agente compiling
graph = StateGraph(MessagesState)

graph.add_node("llm", llm_call)
graph.add_node("tool_node", tool_node)
graph.add_edge(START, "llm")
graph.add_conditional_edges(
    "llm",
    should_continue,
    ["tool_node", END]
)
graph.add_edge("tool_node", "llm")

agent = graph.compile()
###############################################################################

def main(argc, argv):
    DEBUG = 0
    if "DEBUG" in argv:
        DEBUG = 1

    state: MessagesState = {
        "messages": [],
        "llm_calls": 0
    }

    print("Hi!")
    msg = input()    
    state["messages"].append(HumanMessage(msg))
    state = agent.invoke({ "messages": state["messages"] })

    for m in state["messages"]:
        m.pretty_print()


if __name__ == "__main__":
    main(len(sys.argv), sys.argv)
