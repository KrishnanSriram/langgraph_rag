
from langchain.schema import Document
from langchain_ollama import OllamaEmbeddings
from typing import List
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def use_embedding_model(model_name: str = "nomic-embed-text") ->OllamaEmbeddings:
  embedding_model = OllamaEmbeddings(model=model_name)
  return embedding_model

def db_persist_retreive(doc: List[Document], model: OllamaEmbeddings):
  db = Chroma.from_documents(docs, model)
  # retriever = db.as_retriever()
  retriever = db.as_retriever(search_kwargs={"k": 2})
  return (db, retriever)


def chat_prompt() -> ChatPromptTemplate:
  template = """Answer the question based only on the following context:
  {context}
  Question: {question}
  """
  prompt = ChatPromptTemplate.from_template(template)
  return prompt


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

def main():
  db, retriever = db_persist_retreive(doc=docs, model=use_embedding_model())
  qa_chain = (
    { "context": retriever | format_docs,
     "question": RunnablePassthrough() }
  ) | chat_prompt() | ChatOllama(model="llama3.2") | StrOutputParser()
  result = qa_chain.invoke("When are the opening hours?")
  print(result)


if __name__ == "__main__":
  main()

