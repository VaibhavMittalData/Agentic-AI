from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.graph import StateGraph,START,END
from typing import TypedDict

load_dotenv()

model = ChatGroq(model ="llama-3.3-70b-versatile",temperature=0.7)

class LlmState(TypedDict):

    question:str
    answer: str

def answer_question(state: LlmState) -> LlmState:

    question = state["question"]   
    result = model.invoke(question).content
    state["answer"] = result 
    return state

graph = StateGraph(LlmState)

graph.add_node('answer_question',answer_question)
graph.add_edge(START,'answer_question')
graph.add_edge('answer_question',END)

workflow = graph.compile()
output = workflow.invoke({"question": "Hello, how are you?"})
print(output)

