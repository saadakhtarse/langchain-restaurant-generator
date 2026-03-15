from secret_key import secret_key
from langchain_core.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser

import os
# Setup
os.environ['ANTHROPIC_API_KEY'] = secret_key
llm = ChatAnthropic(model="claude-haiku-4-5")
parser = StrOutputParser()

def generate_restaurant_name_and_items(cuisine):
    # -------------------------- RESTAURANT ----------------------------------------- 1
    prompt_template_name = PromptTemplate(
        input_variables=['cuisine_name'],
        template="I want to open a restaurant for {cuisine_name} food. Suggest a fancy name for this. Return ONLY the name, nothing else. No explanation, no punctuation."
    )
    restaurant_name_chain = prompt_template_name | llm | parser

    # ---------------------------- MENU --------------------------------------------- 2
    prompt_template_item = PromptTemplate(
        input_variables=['restaurant_name'],
        template="Suggest some menu items for {restaurant_name}. Return ONLY a comma separated list of food items, no headings or extra text."
    )
    food_items_chain = prompt_template_item | llm | parser

    # ---------------------------- RUN --------------------------------------- 3
    restaurant_name = restaurant_name_chain.invoke({"cuisine_name": cuisine})
    menu_items = food_items_chain.invoke({"restaurant_name": restaurant_name})

    return {"restaurant_name": restaurant_name, "menu_items": menu_items}

if __name__ == "__main__":
    print(generate_restaurant_name_and_items("Italian"))
