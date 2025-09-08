from langchain_ollama import ChatOllama
print(ChatOllama(model="llama3.2").invoke("Say 'ready' if you can hear me.").content)
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
# 1. Load the Ollama model
llm = ChatOllama(model="llama3.2")
# 2. Create a prompt template for summarization
my_template = """
Summarize the following text in {style} form:

{text}
"""
prompt = PromptTemplate(
    input_variables=["style", "text"],
    template=my_template
)
final_prompt = prompt.format(
    style="2 lines",
    text="Once, there was a hare who was best friends with a tortoise. The hare was very proud of how fast he could run, so one day, he challenged the tortoise to a race. The tortoise agreed, even though everyone thought he was way too slow to win. The race began, and the hare raced so fast that he was far ahead of the tortoise.Feeling confident, the hare decided to take a nap under a tree while the tortoise kept going, step by step. When the hare woke up, he was shocked to see the tortoise crossing the finish line. The tortoise had won the race!Moral of the story: It doesn’t matter how fast or strong you are—what matters is being steady and never giving up. And don’t be too proud, it can cause trouble!"
)

print(final_prompt)
# 3. Send the prompt to the model
response = llm.invoke(final_prompt)

# 4. Print the AI's summary
print("\n--- AI Summary ---")
print(response.content)


