!pip install -q gradio chromadb pypdf sentence-transformers google-generativeai

import gradio as gr
import chromadb
import google.generativeai as genai
import uuid
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

#-----------------------------------
#Gemini API
#-------------------------------------
genai.configure("YOUR_API_KEY_HERE")
llm=genai.GenerativeModel("gemini-2.5-flash")

#------------------------------------------
#Embedding Model
#-----------------------------------------

print("Loading Embedding Model......")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
print("Embedding Model Loaded!")

#------------------------------------------
#ChromaDB
#------------------------------------------
client=chromadb.Client()
collection=client.get_or_create_collection("rag_docs")

#-----------------------------------------
#Extract PDF Text
#-----------------------------------------
def extract_text(pdf):
  reader=PdfReader(pdf.name)
  text=""
  for page in reader.pages:
    page_text=page.extract_text()
    if page_text:
      text+=page_text+"\n"
  return text

#----------------------------------------
#Upload PDF
#----------------------------------------
def upload_pdf(pdf):
  global collection

  text=extract_text(pdf)
  chunks=chunk_text(text)

  print(f"Chunks Created: {len(chunks)}")

  embeddings= embedder.encode(chunks).tolist()

  # Reset collection for new PDF
  try:
    client.delete_collection("rag_docs")
  except:
    pass
  
  collection=client.get_or_create_collection("rag_docs")

  collection.add(
      documents=chunks,
      embeddings =embeddings,
      ids=[str(uuid.uuid4()) for _ in chunks]

  )

  return f"->PDF Indexed Successfully ({len(chunks)} chunks)"

#--------------------------------------
#Ask Question
#--------------------------------------
def ask(quetsion):
  query_embedding=embedding.encode(question).tolist()

  result=collection.query(
      query_embeddings=[query_embedding],
      n_results=3
  )

  context="\n".join(result["documents"][0])
  context=context[:4000] #prevent timeout

  prompt=f"""
  Answer ONLY using the context below.
  If the answer is not found, say:
  'I couldn't find the answer int he document.'

  Context:
  {context}

  Question:
  {question}
  """

  response=llm.generate_text(prompt)

  return response.text

#-------------------------------
#Gradio Interface
#------------------------------
with gr.Blocks() as demo:
    gr.Markdown("# 📄 RAG PDF Chatbot")

    pdf = gr.File(label="Upload PDF")
    upload_btn = gr.Button("Index PDF")
    status = gr.Textbox(label="Status")

    upload_btn.click(upload_pdf, inputs=pdf, outputs=status)

    question = gr.Textbox(label="Ask a Question")
    ask_btn = gr.Button("Ask")
    answer = gr.Textbox(label="Answer", lines=10)

    ask_btn.click(ask, inputs=question, outputs=answer)

demo.launch(debug=True)
