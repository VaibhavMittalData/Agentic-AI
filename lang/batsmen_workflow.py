from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
import operator

class BatsmanState(TypedDict):
    runs: int
    balls: int
    fours: int
    six: int
    strike_rate: Annotated[float, operator.add]
    balls_per_boundary: Annotated[float, operator.add]
    boundary_percentage: Annotated[float, operator.add]
    summary: str

def compute_strike_rate(state: BatsmanState):
    return {
        "strike_rate": (state['runs'] / state['balls']) * 100
        }
    

def compute_balls_per_boundary(state: BatsmanState):
    boundary = state['fours'] + state['six']
    return {
        "balls_per_boundary": state['balls'] / boundary if boundary != 0 else 0
    }

def compute_boundary_percentage(state: BatsmanState):
    boundary_runs = (state['fours'] * 4) + (state['six'] * 6)
    return {
        "boundary_percentage": (boundary_runs / state['runs']) * 100 if state['runs'] != 0 else 0
    }

def generate_summary(state: BatsmanState):
    return {
        "summary": f"""
Strike Rate: {state['strike_rate']:.2f}
Balls per boundary: {state['balls_per_boundary']:.2f}
Boundary percent: {state['boundary_percentage']:.2f}
"""
    }

graph = StateGraph(BatsmanState)

graph.add_node('compute_strike_rate', compute_strike_rate)
graph.add_node('compute_balls_per_boundary', compute_balls_per_boundary)
graph.add_node('compute_boundary_percentage', compute_boundary_percentage)
graph.add_node('generate_summary', generate_summary)

graph.add_edge(START, 'compute_strike_rate')
graph.add_edge(START, 'compute_balls_per_boundary')
graph.add_edge(START, 'compute_boundary_percentage')

graph.add_edge('compute_strike_rate', 'generate_summary')
graph.add_edge('compute_balls_per_boundary', 'generate_summary')
graph.add_edge('compute_boundary_percentage', 'generate_summary')

graph.add_edge('generate_summary', END)

workflow = graph.compile()

initial_state = {
    'runs': 100,
    'balls': 50,
    'fours': 6,
    'six': 4
}

result = workflow.invoke(initial_state)
print(result['summary'])