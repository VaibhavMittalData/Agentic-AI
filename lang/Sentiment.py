from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)

class Sentiment(BaseModel):
    sentiment: Literal['Positive', 'Negative'] = Field(description='Sentiment of the review')

structured_model = model.with_structured_output(Sentiment)

class Diagnosis(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(description='The category of issue mentioned in the review')
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(description='The emotional tone expressed by the user')
    urgency: Literal["low", "medium", "high"] = Field(description='How urgent or critical the issue appears to be')

structured_model_2 = model.with_structured_output(Diagnosis)

class ReviewState(TypedDict):
    comment: str
    sentiment: Literal["Positive", "Negative"]
    diagnosis: dict
    response: str

def get_sentiment(state: ReviewState):
    prompt = f'For the following review find out the sentiment \n {state["comment"]}'
    sentiment = structured_model.invoke(prompt).sentiment
    return {'sentiment': sentiment}

def check_sentiment(state: ReviewState) -> Literal['positive_response', 'run_diagnosis']:
    sentiment = state['sentiment']
    if sentiment == 'Positive':
        return 'positive_response'
    else:
        return 'run_diagnosis'

def positive_response(state: ReviewState):
    prompt = f"""Write a warm thank-you message in response to this review:"{state['comment']}"Also, kindly ask the user to leave feedback on our website."""
    res = model.invoke(prompt).content
    return {'response': res}

def run_diagnosis(state: ReviewState):
    prompt = f"""Diagnose this negative review:{state['comment']}Return issue_type, tone, and urgency."""
    response = structured_model_2.invoke(prompt)
    return {'diagnosis': response.model_dump()}

def negative_response(state: ReviewState):
    diagnosis = state['diagnosis']

    prompt = f"""You are a support assistant.
        The user had a '{diagnosis['issue_type']}' issue, sounded '{diagnosis['tone']}',
        and marked urgency as '{diagnosis['urgency']}'.
    Write an empathetic, helpful resolution message.
    """
    response = model.invoke(prompt).content

    return {'response': response}

graph = StateGraph(ReviewState)

graph.add_node('get_sentiment',get_sentiment)
graph.add_node('negative_response',negative_response)
graph.add_node('run_diagnosis',run_diagnosis)
graph.add_node('positive_response',positive_response)


graph.add_edge(START,'get_sentiment')

graph.add_conditional_edges('get_sentiment',check_sentiment)
graph.add_edge('positive_response',END)
graph.add_edge('run_diagnosis','negative_response')
graph.add_edge('negative_response',END)

workflow = graph.compile()

initial_state={
    'comment': f"I’ve been trying to log in for over an hour now, and the app keeps freezing on the authentication screen. I even tried reinstalling it, but no luck. This kind of bug is unacceptable, especially when it affects basic functionality."
}

ans = workflow.invoke(intial_state)
print(ans['diagnosis'])