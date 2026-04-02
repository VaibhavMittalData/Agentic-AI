from dotenv import load_dotenv 
from langchain_core.messages import AIMessage,HumanMessage,SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START,END
from typing import TypedDict,Literal,Annotated
from pydantic import BaseModel,Field
import operator

load_dotenv()

model = ChatGroq(model ="llama-3.3-70b-versatile",temperature=0.5)

class TweetEvaluation(BaseModel):
    evaluation : Literal['Approved','Need Improvement']
    feedback : str 

evaluation_model = model.with_structured_output(TweetEvaluation)

class TweetState(TypedDict):
    topic: str
    tweet: str
    evaluation: Literal['Approved','Need Improvement']
    feedback: str
    iteration: int
    max_iteration: int

    tweet_history: Annotated[list[str],operator.add]
    feedback_history: Annotated[list[str],operator.add]

def generate_tweet(state: TweetState):
    topic = state['topic']
    message = [
        SystemMessage(content="You are a funny and clever Twitter/X influencer."),
        HumanMessage(content=f'''Write a short, original, and hilarious tweet on the topic: "{topic}".

    Rules:
    - Do NOT use question-answer format.
    - Max 280 characters.
    - Use observational humor, irony, sarcasm, or cultural references.
    - Think in meme logic, punchlines, or relatable takes.
    - Use simple, day to day english'''),
        ]

    response = model.invoke(message).content
    return {'tweet':response,'tweet_history':[response]}

def evaluate_tweet(state: TweetState):

    messages = [
        SystemMessage(content="You are a ruthless, no-laugh-given Twitter critic. You evaluate tweets based on humor, originality, virality, and tweet format."),
        HumanMessage(content=f"""
    Evaluate the following tweet:

    Tweet: "{state['tweet']}"

    Use the criteria below to evaluate the tweet:

    1. Originality – Is this fresh, or have you seen it a hundred times before?  
    2. Humor – Did it genuinely make you smile, laugh, or chuckle?  
    3. Punchiness – Is it short, sharp, and scroll-stopping?  
    4. Virality Potential – Would people retweet or share it?  
    5. Format – Is it a well-formed tweet (not a setup-punchline joke, not a Q&A joke, and under 280 characters)?

    Auto-reject if:
    - It's written in question-answer format
    - It exceeds 280 characters
    - It reads like a traditional setup-punchline joke
    - Dont end with generic, throwaway lines

    ### Respond ONLY in structured format:
    - evaluation: "Approved" or "Need Improvement"  
    - feedback: One paragraph explaining the strengths and weaknesses 
    """)
        ]

    response = evaluation_model.invoke(messages)

    return {
        'evaluation':response.evaluation,
        'feedback': response.feedback,
        'feedback_history': [response.feedback]
    }

def optimize_tweet(state: TweetState):
    messages = [
        SystemMessage(content="You improve tweets based on feedback."),
        HumanMessage(content=f"""
    Improve this tweet based on feedback.

    Tweet: {state['tweet']}
    Feedback: {state['feedback']}
    """)
    ]

    response = model.invoke(messages).content

    return {
        'tweet': response,
        'iteration': state['iteration'] + 1,
        'tweet_history': [response]
    }

def route_evaluation(state: TweetState):

    if state['evaluation'] == 'Approved' or state['iteration'] >= state['max_iteration']:
        return 'Approved'
    else:
        return 'Need_Improvement'

graph = StateGraph(TweetState)

graph.add_node('generate', generate_tweet)
graph.add_node('evaluate', evaluate_tweet)
graph.add_node('optimize', optimize_tweet)

graph.add_edge(START, 'generate')
graph.add_edge('generate', 'evaluate')

graph.add_conditional_edges(
    'evaluate',
    route_evaluation,
    {'Approved': END, 'Need_Improvement': 'optimize'}
)

graph.add_edge('optimize', 'evaluate')

workflow = graph.compile()

initial_state = {
    "topic": "CSK",
    "iteration": 1,
    "max_iteration": 5,
    "tweet_history": [],
    "feedback_history": []
}

result = workflow.invoke(initial_state)
print(result['iteration'])