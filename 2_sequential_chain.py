from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

os.environ['LANGCHAIN_PROJECT'] = 'langsmith-sequential-demo'

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

llm1 = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",
    task="text-generation"
)
model1 = ChatHuggingFace(llm=llm1)

llm2 = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",
    task="text-generation"
)
model2 = ChatHuggingFace(llm=llm2)


parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

config ={
    'run_name': 'sequential-chain-demo',
    'tags': ['sequential-chain', 'huggingface', 'demo'],
    'metadata': {'model1': 'openai/gpt-oss-120b', 'model2': 'deepseek-ai/DeepSeek-V4-Pro'},
}

result = chain.invoke({'topic': 'Unemployment in India'}, config=config)

print(result)
