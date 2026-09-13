import asyncio
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import SystemMessagePromptTemplate, ChatPromptTemplate
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from pydantic import SecretStr, BaseModel, Field
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

#TODO: Info about app:
# HOBBIES SEARCHING WIZARD
# Searches users by hobbies and provides their full info in JSON format:
#   Input: `I need people who love to go to mountains`
#   Output:
#     ```json
#       "rock climbing": [{full user info JSON},...],
#       "hiking": [{full user info JSON},...],
#       "camping": [{full user info JSON},...]
#     ```
# ---
# 1. Since we are searching hobbies that persist in `about_me` section - we need to embed only user `id` and `about_me`!
#    It will allow us to reduce context window significantly.
# 2. Pay attention that every 5 minutes in User Service will be added new users and some will be deleted. We will at the
#    'cold start' add all users for current moment to vectorstor and with each user request we will update vectorstor on
#    the retrieval step, we will remove deleted users and add new - it will also resolve the issue with consistency
#    within this 2 services and will reduce costs (we don't need on each user request load vectorstor from scratch and pay for it).
# 3. We ask LLM make NEE (Named Entity Extraction) https://cloud.google.com/discover/what-is-entity-extraction?hl=en
#    and provide response in format:
#    {
#       "{hobby}": [{user_id}, 2, 4, 100...]
#    }
#    It allows us to save significant money on generation, reduce time on generation and eliminate possible
#    hallucinations (corrupted personal info or removed some parts of PII (Personal Identifiable Information)). After
#    generation we also need to make output grounding (fetch full info about user and in the same time check that all
#    presented IDs are correct).
# 4. In response we expect JSON with grouped users by their hobbies.
# ---
# This sample is based on the real solution where one Service provides our Wizard with user request, we fetch all
# required data and then returned back to 1st Service response in JSON format.
# ---
# Useful links:
# Chroma DB: https://docs.langchain.com/oss/python/integrations/vectorstores/index#chroma
# Document#id: https://docs.langchain.com/oss/python/langchain/knowledge-base#1-documents-and-document-loaders
# Chroma DB, async add documents: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.aadd_documents
# Chroma DB, get all records: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.get
# Chroma DB, delete records: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.delete
# ---
# TASK:
# Implement such application as described on the `flow.png` with adaptive vector based grounding and 'lite' version of
# output grounding (verification that such user exist and fetch full user info)

def get_about_user(user: dict[str, Any]) -> str:
  print(f"processing user {user}")
  return f'"{user["id"]}": "{user["about_me"]}"'

def get_embeddings(embeddings: AzureOpenAIEmbeddings, text: str) -> str:
  print(f"creating embeddings for {text}")
  vector = embeddings.embed_query(text)
  return vector

async def store_embeddings(store: Chroma, documents: list[Document], batch_size: int = 100) -> Any:
  print(f"storing embeddings: {len(documents)}")
  # 1. Split all `documents` on batches (100 documents in 1 batch). We need it since Embedding models have limited context window
  document_batches = [documents[i:i + batch_size] for i in range(0, len(documents), batch_size)]
  tasks = []
  for batch in document_batches:
    tasks.append(store.aadd_documents(documents=batch))
  vectorstores = await asyncio.gather(*tasks)
  return vectorstores

async def main():
  print("Query sample:")
  print("  - I need people who love to go to mountains?")

  embeddings = AzureOpenAIEmbeddings(
      model="text-embedding-3-small-1",
      azure_endpoint=DIAL_URL,
      openai_api_key=SecretStr(API_KEY),
      api_version="",
      dimensions=384,
  )
  vector_store = Chroma(
      collection_name="about_user",
      embedding_function=embeddings,
      persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
  )

  # load users from UserService
  userClient = UserClient()
  users = userClient.get_all_users()
  # users = await userClient.get_user(0)
  print(f"loaded {len(users)} users")

  # transform to get only id and about and store generated embeddings
  user_embeddings = list[Document]
  for user in users:
    user_about = get_about_user(user)
    user_embedding = get_embeddings(embeddings, user_about)
    user_embeddings.append[Document(user_embedding)]
    
  vectorstore = store_embeddings(vector_store, user_embeddings)

  user_question = input("> ").strip()
  print(f"User asked: {user_question}")
  q_embedding = get_embeddings(embeddings, user_question)
  search_result = vector_store.similarity_search_by_vector([q_embedding])
  for result in search_result:
    print(f"found document: {result}")

if __name__ == "__main__":
  asyncio.run(main())
