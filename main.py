from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

def main():
    print("Hello from langchain-course!")
    information = """
Pichai Sundararajan (born June 10, 1972), better known as Sundar Pichai (pronounced: /ˈsʊndɜːr pɪˈtʃeɪ/), is an Indian-American business executive.[3][4] He is the chief executive officer (CEO) of Alphabet Inc. and its subsidiary Google.[5]

Pichai began his career as a materials engineer. Following a short stint at the management consulting firm McKinsey & Co., Pichai joined Google in 2004,[6] where he led the product management and innovation efforts for a suite of Google's client software products, including Google Chrome and ChromeOS, as well as being largely responsible for Google Drive. In addition, he went on to oversee the development of other applications such as Gmail and Google Maps.

Pichai was selected to become the next CEO of Google on August 10, 2015, after previously being appointed chief product officer by then CEO Larry Page. On October 24, 2015, he stepped into the new position at the completion of the formation of Alphabet Inc., the new holding company for the Google company family. He was appointed to the Alphabet Board of Directors in 2017.[7] As of May 2025, his net worth is estimated at US$1.1 billion.[8]

Early life and education
Pichai was born on June 10, 1972[9][10][11] in Madurai, Tamil Nadu, India,[12][6][13] to a Tamil Hindu family. His mother, Lakshmi, was a stenographer, and his father, Regunatha Pichai, was an electrical engineer at GEC, the British conglomerate.[14][15]

Pichai completed schooling in Jawahar Vidyalaya Senior Secondary School[16] in Ashok Nagar, Chennai and completed the Class XII from Vana Vani school at IIT Madras.[17][18] He earned a B.Tech in metallurgical engineering from IIT Kharagpur.[19] He holds an MS from Stanford University in materials science and engineering and an MBA from the Wharton School of the University of Pennsylvania,[20] where he was named a Siebel Scholar and a Palmer Scholar, respectively.[9][21][22]
"""

    summary_template = """
    given the information {information} about a person, I want you to creare:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template= summary_template
    )

    llm = ChatGoogleGenerativeAI(temperature = 0, model = "gemini-2.5-flash")
    chain = summary_prompt_template | llm
    #first we want to format the input using the prompt template, and then pass the resulting prompt to the llm
    #to generate the response. The resulting object is called the runnable object. We can invoke this method 
    #with some input variables matching the prompt template
    response = chain.invoke(input= {'information': information})
    print(response.content)

if __name__ == "__main__":
    main()
