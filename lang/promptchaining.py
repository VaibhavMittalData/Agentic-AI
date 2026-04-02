from langgraph.graph import StateGraph,START,END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict

load_dotenv()

model = ChatGroq(model ="llama-3.3-70b-versatile",temperature=0.8)

class ChainState(TypedDict):
    topic: str
    outline: str
    content: str

def generate_outline(state: ChainState) -> ChainState:
    title = state['topic']
    prompt = f'Generate a detailed outline for a blog on the topic - {title}'

    out_line = model.invoke(prompt).content
    state['outline'] = out_line

    return state

def generate_blog(state: ChainState) -> ChainState:
    title = state['topic']
    out_line = state['outline']

    prompt = f'Write a detailed blog on the title - {title} using the follwing outline \n {outline}'

    content = model.invoke(prompt).content

    state['content'] = content

    return state

graph = StateGraph(ChainState)

graph.add_node('generate_outline',generate_outline)
graph.add_node('generate_blog',generate_blog)

graph.add_edge(START,'generate_outline')
graph.add_edge('generate_outline','generate_blog')
graph.add_edge('generate_blog',END)

workflow = graph.compile()

answer = workflow.invoke({"Topic": "Beautiful Day"})
print(answer['outline'])