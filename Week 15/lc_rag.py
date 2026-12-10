"""Week 14's RAG idea written with LangChain's building blocks."""
from lc_common import MiniLMEmbeddings, get_llm
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore

documents = [
    Document("Dropout randomly switches off neurons during training to reduce overfitting.", metadata={"week": 5}),
    Document("K-Means groups data points into k clusters around centroids.", metadata={"week": 4}),
    Document("ResNet adds a block's input to its output: a skip connection.", metadata={"week": 6}),
    Document("IoU is the overlap of two boxes divided by their combined area.", metadata={"week": 8}),
    Document("Word Error Rate counts wrong, missing and extra words in a transcript.", metadata={"week": 12}),
]

store = InMemoryVectorStore(MiniLMEmbeddings())
store.add_documents(documents)

question = "How is speech recognition quality measured?"
for doc, score in store.similarity_search_with_score(question, k=2):
    print(f"{score:.3f}  week {doc.metadata['week']}: {doc.page_content}")

retriever = store.as_retriever(search_kwargs={"k": 2})


def format_docs(docs):
    return "\n".join(f"[week {d.metadata['week']}] {d.page_content}" for d in docs)


prompt = ChatPromptTemplate.from_template(
    "Answer from the context only, in one sentence, and name the week. "
    "If the answer is not there, say 'I don't know'.\n\nContext:\n{context}\n\nQuestion: {question}"
)

# The question goes to the retriever (-> context) and, unchanged, into the prompt
chain = ({"context": retriever | format_docs, "question": RunnablePassthrough()}
         | prompt | get_llm(max_tokens=80) | StrOutputParser())

for q in [question, "What is a skip connection?", "Who won the 2018 World Cup?"]:
    print("\nQ:", q)
    print("A:", chain.invoke(q))
