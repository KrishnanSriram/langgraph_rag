from langchain.schema import Document
from langchain_ollama import OllamaEmbeddings
from typing import List
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from typing import Annotated, Literal, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field
from langchain import hub
from langgraph.graph import StateGraph, END

prompt = hub.pull("rlm/rag-prompt")

def use_embedding_model(model_name: str = "nomic-embed-text") ->OllamaEmbeddings:
  embedding_model = OllamaEmbeddings(model=model_name)
  return embedding_model


def use_llm_model(mode_name: str = "deepseek-r1:14b") -> ChatOllama:
   return ChatOllama(model=mode_name)


# def db_persist_retreive(doc: List[Document], model: OllamaEmbeddings):
  # db = Chroma.from_documents(docs, model)
  # # retriever = db.as_retriever()
  # retriever = db.as_retriever(search_kwargs={"k": 2})
  # return (db, retriever)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


docs = [
    Document(
        page_content="Bella Vista is owned by Antonio Rossi, a renowned chef with over 20 years of experience in the culinary industry. He started Bella Vista to bring authentic Italian flavors to the community.",
        metadata={"source": "owner.txt"},
    ),
    Document(
        page_content="Bella Vista offers a range of dishes with prices that cater to various budgets. Appetizers start at $8, main courses range from $15 to $35, and desserts are priced between $6 and $12.",
        metadata={"source": "dishes.txt"},
    ),
    Document(
        page_content="Bella Vista is open from Monday to Sunday. Weekday hours are 11:00 AM to 10:00 PM, while weekend hours are extended from 11:00 AM to 11:00 PM.",
        metadata={"source": "restaurant_info.txt"},
    ),
    Document(
        page_content="Bella Vista offers a variety of menus including a lunch menu, dinner menu, and a special weekend brunch menu. The lunch menu features light Italian fare, the dinner menu offers a more extensive selection of traditional and contemporary dishes, and the brunch menu includes both classic breakfast items and Italian specialties.",
        metadata={"source": "restaurant_info.txt"},
    ),
]

db = Chroma.from_documents(docs, use_embedding_model())
# retriever = db.as_retriever()
retriever = db.as_retriever(search_kwargs={"k": 2})

class AgentState(TypedDict):
   messages: List[BaseMessage]
   documents: List[Document]
   on_topic: str


# Check if we ewally need this class. Can we not handle this with a simple function itself?
class GradeQuestion(BaseModel):
  """Boolean value to check whether a question is releated to the restaurant Bella Vista"""

  score: str = Field(
      description="Question is about restaurant? If yes -> 'Yes' if not -> 'No'"
  )

def question_classifier(state: AgentState):
    question = state["messages"][-1].content

    system = """You are a classifier that determines whether a user's question is about one of the following topics:

    1. Information about the owner of Bella Vista, which is Antonio Rossi.
    2. Prices of dishes at Bella Vista (restaurant).
    3. Opening hours of Bella Vista (restaurant).

    If the question IS about any of these topics, respond with 'Yes'. Otherwise, respond with 'No'. Remember, ONLY YES or NO, nothing else in the reponse!
    """

    grade_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "User question: {question}"),
        ]
    )

    llm = ChatOllama(model="gemma3:12b")
    structured_llm = llm.with_structured_output(GradeQuestion)
    grader_llm = grade_prompt | structured_llm
    result = grader_llm.invoke({"question": question})
    print("RESULT of processing question - ", result)
    state["on_topic"] = result.score.lower()
    return state


def on_topic_router(state):
    on_topic = state["on_topic"]
    if on_topic.lower() == "yes":
        return "on_topic"
    return "off_topic"


def retrieve(state):
    question = state["messages"][-1].content
    documents = retriever.invoke(question)
    state["documents"] = documents
    return state


def generate_answer(state):
    question = state["messages"][-1].content
    documents = state["documents"]
    rag_chain = prompt | use_llm_model()
    generation = rag_chain.invoke({"context": documents, "question": question})
    state["messages"].append(generation)
    return state


def off_topic_response(state: AgentState):
    state["messages"].append(AIMessage(content="I cant respond to that!"))
    return state



def main():
  workflow = StateGraph(AgentState)
  workflow.add_node("topic_decision", question_classifier)
  workflow.add_node("off_topic_response", off_topic_response)
  workflow.add_node("retrieve", retrieve)
  workflow.add_node("generate_answer", generate_answer)

  workflow.add_conditional_edges(
      "topic_decision",
      on_topic_router,
      {
          "on_topic": "retrieve",
          "off_topic": "off_topic_response",
      },
  )

  workflow.add_edge("retrieve", "generate_answer")
  workflow.add_edge("generate_answer", END)
  workflow.add_edge("off_topic_response", END)

  workflow.set_entry_point("topic_decision")
  graph = workflow.compile()

  response = graph.invoke(
    input={
        "messages": [HumanMessage(content="When does the bella vista restaurant open?")]
    }
  )

  print(response)

  # graph.invoke(
  #   input={"messages": [HumanMessage(content="What is articial intelligence?")]}
  # )


if __name__ == "__main__":
   main()