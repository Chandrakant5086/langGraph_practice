from  langgraph.graph  import  StateGraph,START,END
from typing import  TypedDict,Literal
from dotenv import load_dotenv
from pydantic import BaseModel,Field
from langchain_groq import ChatGroq


load_dotenv()

model=ChatGroq(model='openai/gpt-oss-120b')

class SentimentSchema(BaseModel):
    sentiment:Literal['positive','negative']=Field(description='sentiment of the review')

class DiagnosisSchema(BaseModel):
    issue_type:Literal['UX','performance','Bug','support','other']=Field(description='the category has  the  issue  face  that  showing ')
    tone:Literal['angry','frustrated','cool','other']=Field(description='here  was  the  behave  shown in the  twit')
    urgency:Literal['low','medium','high']


structured_model=model.with_structured_output(SentimentSchema)
structured_model2=model.with_structured_output(DiagnosisSchema)


class ReviewState(TypedDict):
    review:str
    sentiment:Literal['positive','negative']
    diagnosis:dict
    response:str 
def find_sentiment(state:ReviewState):
    prompt=f"""for the following review find  out the sentiment \n {state['review']}'"""
    sentiment=structured_model.invoke(prompt).sentiment
    return {'sentiment':sentiment}

def check_sentiment(State:ReviewState)-> Literal['positive_response','run_diagnosis']:
   if  State['sentiment']=='positive':
    return 'positive_response'
   else:
      return 'run_diagnosis'

def positive_response(State:ReviewState):
   prompt=f"""write  the  thank  you  massage \n\n "{State['review']}"\n\n  and  ask  the  feedback  review to the  user"""
   response=model.invoke(prompt).content
   return  {'response':response}


def run_diagnosis(State:ReviewState):
   
   prompt=f"""this is  the  negative review  we got   the "\n\n"{State['review']}", return  the issue_type, tone,  urgency """
   response=structured_model2.invoke(prompt)
   return {'diagnosis':response.model_dump()}

def negative_response(state:ReviewState):
   diagnosis=state['diagnosis']
   prompt=f"""you are the  support assistant.the  user  had a '{diagnosis['issue_type']}' issue, sounded '{diagnosis['tone']}', and  marked as  urgency as '{diagnosis['urgency']}',
   write the an  empathetic  ,helpful resoluation message"""

   response=model.invoke(prompt).content 

   return{'response':response}
   
   
graph=StateGraph(ReviewState)



# Add nodes FIRST
graph.add_node("find_sentiment", find_sentiment)
graph.add_node("positive_response", positive_response)
graph.add_node("run_diagnosis", run_diagnosis)
graph.add_node("negative_response", negative_response)

# Start edge
graph.add_edge(START, "find_sentiment")

# Conditional routing (ONLY once)
graph.add_conditional_edges(
    "find_sentiment",
    check_sentiment,
    {
        "positive_response": "positive_response",
        "run_diagnosis": "run_diagnosis",
    },
)

# Normal edges
graph.add_edge("positive_response", END)
graph.add_edge("run_diagnosis", "negative_response")
graph.add_edge("negative_response", END)

# Compile workflow
workflow = graph.compile()

# -------------------------
# Run
# -------------------------

initial_state = {
    "review": (
        "I’ve been trying to log in for over an hour now, and the app keeps freezing "
        "on the authentication screen. I even tried reinstalling it, but no luck. "
        "This kind of bug is unacceptable, especially when it affects basic functionality."
    )
}

result = workflow.invoke(initial_state)
print(result)

