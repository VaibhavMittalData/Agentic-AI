from langgraph.graph import StateGraph,START,END
from typing import TypedDict

class BMIState(TypedDict):
    weight_kg: float
    height_m: float
    bmi: float
    category: str


def calculate_bmi(state: BMIState)->BMIState:

    weight = state['weight_kg']
    height = state['height_m']

    bmi = weight/(height**2)
    state['bmi'] = round(bmi,2)
    return state

def set_category(state:BMIState)->BMIState:
     bmi = state['bmi']
     if bmi < 18.5:
        state["category"] = "Underweight"
     elif 18.5 <= bmi < 25:
        state["category"] = "Normal"
     elif 25 <= bmi < 30:
        state["category"] = "Overweight"
     else:
        state["category"] = "Obese"

     return state

graph = StateGraph(BMIState)
graph.add_node('calculate_bmi',calculate_bmi)
graph.add_node('set_category',set_category)
graph.add_edge(START,'calculate_bmi')
graph.add_edge('calculate_bmi','set_category')
graph.add_edge('set_category',END)

workflow = graph.compile()

output = workflow.invoke({'weight_kg':80,'height_m':1.73})

print(output)
