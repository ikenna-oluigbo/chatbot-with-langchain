from ap_keys import my_api_key 
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_classic.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader, SeleniumURLLoader   #WebBaseLoader is faster than SeleniumURLLoader but SeleniumURLLoader is better formatted
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.prompts import PromptTemplate
import pprint
from typing import Dict, List

OPENAI_API_KEY, _ = my_api_key()

documents = [
    "https://beebom.com/what-is-nft-explained/", 
    "https://beebom.com/how-delete-servers-discord/", 
    "https://beebom.com/how-list-groups-linux/",
    "https://beebom.com/how-open-port-linux/", 
    "https://beebom.com/linux-vs-windows/",
]

pdf_documents = ["identity2vec.pdf",
                "bijective.pdf",
]

def scrape_docs_web(urls: List[str]) -> List[Dict]: 
    #Scrape comtent of the URLS using SeleniumURLLoader 
    try:
        loaded_docs = SeleniumURLLoader(urls).load()
        print(f"\nSuccessfully loaded {len(loaded_docs)} documents")
        
        #Print some information about the loaded documents
        for doc in loaded_docs:
            print(f"\nSource: {doc.metadata.get("Source", "No Source")}")
            print(f"\nContent lenght: {len(doc.page_content)} characters")
        
        return loaded_docs
    
    except Exception as e:
        print(f"Error during document loading: {str(e)}")
        return []
    

def scrape_docs_pdf(files: List[str]) -> List[Dict]: 
    #Scrape comtent of the URLS using SeleniumURLLoader 
    try:
        loaded_docs = []
        for file in files:
            f = PyPDFLoader(file).load()
            loaded_docs.extend(f)
        print(f"\nSuccessfully loaded {len(loaded_docs)} documents")
        
        #Print some information about the loaded documents
        for doc in loaded_docs:
            print(f"\nSource: {doc.metadata.get("Source", "No Source")}")
            print(f"\nContent lenght: {len(doc.page_content)} characters")
        
        return loaded_docs
    
    except Exception as e:
        print(f"Error during document loading: {str(e)}")
        return []


def split_documents(pages_content: List[Dict]) -> tuple:
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["/n","/n/n","", " "])

    all_texts, all_metadatas = [], []
    for document in pages_content:
        # Extract text from Document object
        text = document.page_content  # Changed from document to document.page_content
        source = document.metadata.get("source", "")  # Get source from metadata

        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            all_texts.append(chunk)
            all_metadatas.append({"source": source})

    print(f"Created {len(all_texts)} chunks of text")
    return all_texts, all_metadatas
    

def create_vectorstore(texts: List[str], metadatas: List[Dict]):
    """Create Vector Store Using Chroma"""
    embedding_model = OpenAIEmbeddings(api_key=OPENAI_API_KEY, model="text-embedding-3-small")
    
    chroma_db = Chroma.from_texts(texts=texts, 
                                  embedding=embedding_model,
                                  metadatas=metadatas)
    
    return chroma_db


def setup_qa_chain(db):
    """Set up QA chain with polite response template"""
    llm_model = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-5.4", temperature=0.1)
    retriever = db.as_retriever(search_kwargs={"k":5}, search_type="similarity")
    
    # Create a custom prompt template
    template = """
        Please provide a polite and helpful response to the following question, using information from the provided context. 
        Ensure that the tone remains professional, courteous, and empathetic, and tailor your response to directly address the question. 

        ### Context:
        {context}

        ### Question: 
        {question}

        ### Polite Response:
        In your response, consider including:
        - Acknowledge the user’s query and express gratitude for the opportunity to assist.
        - Provide a clear and concise answer that directly addresses the question. Ensure no ambiguity or hallucination.
        - Use positive language and maintain a supportive tone throughout.
        - If applicable, include relevant information or resources that could help further.
        - Conclude by inviting any follow-up questions or providing encouragement for the user’s pursuit of information."""
    
    prompt = PromptTemplate(
        template=template, 
        input_variables=list(("context", "question"))
    )
    
    chain = (
        {"context": retriever, "question": RunnablePassthrough()} 
        | prompt
        | llm_model 
        | StrOutputParser()
    )
    
    return chain, retriever


def process_query(chain_and_retriever, query: str):
    """Process a query and return response"""
    try:
        chain, retriever = chain_and_retriever  # Unpack the tuple

        # Get the response
        response = chain.invoke(query)

        # Get the sources using the retriever
        docs = retriever.invoke(query)
        sources_str = ", ".join([doc.metadata.get("source", "") for doc in docs])

        return {"answer": response, "sources": sources_str}
    except Exception as e:
        print(f"Error processing query: {str(e)}")
        return {
            "answer": "I apologize, but I encountered an error while processing your question.",
            "sources": "",
        }


def main():

    # 1. Scrape documents
    print("Scraping documents...")
    print("1: for only web based text. 2: for only pdf files. 3: Combines context from pdf and web based text")
    
    while True:
        choice = input("Enter 1 or 2 or 3: ").strip()
        if choice == "1":
            pages_content = scrape_docs_web(documents)
            break
        elif choice == "2":
            pages_content = scrape_docs_pdf(pdf_documents)
            break
        elif choice == "3":
            pages_content = scrape_docs_web(documents)
            pdf_doc = scrape_docs_pdf(pdf_documents)
            pages_content.extend(pdf_doc)
            break
        else:
            pprint.pprint("Wrong Choice. Restart and enter either 1 or 2 or 3")

    # 2. Split documents
    print("\nSplitting documents...")
    all_texts, all_metadatas = split_documents(pages_content)

    # 3. Create vector store
    print("\nCreating vector store...")
    db = create_vectorstore(all_texts, all_metadatas)

    # 4. Set up QA chain
    print("\nSetting up QA chain...")
    qa_chain = setup_qa_chain(db)

    # 5. Interactive query loop
    print("\nReady for questions! (Type 'quit' to exit)")
    while True:
        query = input("\nEnter your question: ").strip()

        if not query:
            continue

        if query.lower() == "quit":
            break

        result = process_query(qa_chain, query)

        print("\nResponse:")
        print(result["answer"])

        if result["sources"]:
            print("\nSources:")
            for source in result["sources"].split(","):
                print("- " + source.strip())


if __name__ == "__main__":
    main()