from  langgraph.graph  import  StateGraph,START,END
from typing import  TypedDict,Literal,Annotated
from dotenv import load_dotenv
from pydantic import BaseModel,Field
from langchain_groq import ChatGroq
import os
load_dotenv()
print(os.getenv("GROQ_API_KEY"))

model=ChatGroq(model='openai/gpt-oss-120b')

class Evaluation(BaseModel):
    feedback:str=Field(description='Detailed feedback for  the  essay')
    score:int=Field(description='score out of 10', gt=0, lt=10)

structured_model=model.with_structured_output(Evaluation)
Essay= """India is one of the world’s oldest civilizations, with a history that reflects knowledge, tolerance, and cultural continuity over thousands of years. Despite vast differences in language, religion, and customs, India stands strong as a nation because of its deep belief in unity, coexistence, and respect for diversity.

Geographically, India is richly gifted with the Himalayas in the north, fertile river plains, forests, deserts, and long coastlines, all of which support a wide range of life and livelihoods. These natural features have shaped India’s agriculture, economy, and spiritual traditions since ancient times.

India’s festivals and traditions are not only celebrations but also expressions of shared values such as harmony, compassion, and community living. The country’s independence in 1947 marked the beginning of a democratic journey where equality, justice, and freedom form the foundation of national identity.

As the world’s largest democracy, India balances ancient wisdom with modern progress, continuously striving for development while preserving its cultural roots. In conclusion, India’s true strength lies in its people, whose collective responsibility and shared vision shape the nation’s future."""

    
prompt=f"""the  evaluate  the  essay  on  the basis of   analysis  give  the  score out-off 10 \n'{Essay}' and  give the 
feedback  also"""
response=structured_model.invoke(prompt).feedback
print(response)

class UPSCState(TypedDict):
    Essay:str
    language_feedback:str
    analysis_feedback:str
    clarity_feedback:str
    overall_feedback:str
    individual_score: Annotated[list[int], ...]
    avg_score:int  

def evaluate_language(State:UPSCState):
    prompt=f""" form the  given  essay  evaluate  the language quality \n '{State['Essay']}' \n and  the  feedback and generate  the score out-off 10"""
    output=structured_model.invoke(prompt).feedback
    return {'language_feedback':output,'ind_score':[output.score]}

def evaluate_analysis(State:UPSCState):
    prompt=f""" form the  given essay find out the  depth  of analysis quality \n '{State['Essay']}' \n and  the  feedback and generate the score out-off 10"""
    output=structured_model.invoke(prompt).feedback
    return {'language_analysis':output,'ind_score':[output.score]}


def evaluate_analysis(State:UPSCState):
    prompt=f""" form the  given essay find out the  depth  of analysis quality \n '{State['Essay']}' \n and  the  feedback and generate the score out-off 10"""
    output=structured_model.invoke(prompt).feedback
    return {'language_analysis':output,'ind_score':[output.score]}


def evaluate_thought(State:UPSCState):
    prompt=f""" form the  given essay find out the   thought of  quality \n '{State['Essay']}' \n and  the  feedback and generate the score out-off 10"""
    output=structured_model.invoke(prompt).feedback
    return {'language_analysis':output,'ind_score':[output.score]}

def final_evaluation(State:UPSCState):
    prompt=f""" Based on the following feedbacks create a summarized feedback \n '{State['language_feedback']}' \n and  the  feedback and generate the score out-off 10"""
    overall_feedback=structured_model.invoke(prompt).feedback
    #  here  we have  to  calculate the  avg  of the  score 
    avg_score=sum(State['ind_score'])/len(State['ind_score'])
    return {'language_analysis':overall_feedback,'avg_score':avg_score}


#graph node  set up  for the  the write 

graph=StateGraph(UPSCState)
graph.add_node('evaluate_language',evaluate_language)
graph.add_node('evaluate_analysis',evaluate_analysis)
graph.add_node('evaluate_thought',evaluate_thought)
graph.add_node('final_evaluation',final_evaluation)


#  add  edges for  the  graph the  

graph.add_edge(START,'evaluate_language')
graph.add_edge(START,'evaluate_analysis')
graph.add_edge(START,'evaluate_thought')

graph.add_edge('evaluate_language','final_evaluation')
graph.add_edge('evaluate_analysis','final_evaluation')
graph.add_edge('evaluate_thought','final_evaluation')

graph.add_edge('final_evaluation', END)

workflow=graph.compile()











