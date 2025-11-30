import torch
import gradio as gr
# Use a pipeline as a high-level helper
from transformers import pipeline

#summarizer = pipeline("summarization", model="facebook/bart-large-cnn", dtype = torch.bfloat16)


model_path="../.venv/Lib/site-packages/transformers/models/models--facebook--bart-large-cnn/snapshots/37f520fa929c961707657b28798b30c003dd100b"
#model_path="C:\Users\hp\Desktop\GenIA projects\.venv\Lib\site-packages\transformers\models\snapshots\facebook/bart-large-cnn\37f520fa929c961707657b28798b30c003dd100b"

summarizer = pipeline("summarization", model=model_path,
                dtype =torch.bfloat16)


article = """A plant pathologist or a student taking plant pathology is often asked by friends or associates the following questions. What is wrong with my plant; followed by, what can I do to get rid of the problem? It may be too late to help the specific plant when the question is asked, but proper diagnosis may be extremely important in preventing the problem on other plants or in preventing the problem in the future.
How does a plant pathologist or a plant pathology student go about diagnosing plant problems? The diagnostician must have very good observation skills, and s/he also needs to be a good detective. It is important to keep an open mind until all of the facts related to the problem can be collected. The possibility of multiple causal factors must also be considered.

Control measures depend on proper identification of diseases and of the causal agents. Therefore, diagnosis is one of the most important aspects of a plant pathologist's training. Without proper identification of the disease and the disease-causing agent, disease control measures can be a waste of time and money and can lead to further plant losses. Proper disease diagnosis is therefore vital.

Often, plant pathologists have to rely on symptoms for the identification of a disease problem. For example, Dr. Shoe is asked by Ms. Green to examine azaleas in her nursery. When Dr. Shoe gets to the nursery, he observes that the azaleas in Greenhouse 1 are wilted. When he removes plants from their pots, the roots appear to be rotten. Ms. Green wants to know right away what she should do with the azaleas in Greenhouse 2 where no wilting is currently being observed. Dr. Shoe is asked to make recommendations even before he has looked at plants in the second greenhouse. Because similar symptoms can be produced in response to different causal agents, the use of symptoms alone is often an inadequate method for disease identification. The identification of the disease-causing agent may take a week or more. What can Dr. Shoe do for Ms. Green now?.
"""
#print(summarizer(ARTICLE, max_length=130, min_length=30, do_sample=False))

def summary (article):
    output = summarizer(article)
    return output[0]['summary_text']

gr.close_all()

# demo = gr.Interface(fn=summary, inputs="text",outputs="text")
demo = gr.Interface(fn=summary,
                    inputs=[gr.Textbox(label="Input text to summarize",lines=6)],
                    outputs=[gr.Textbox(label="Summarized text",lines=4)],
                    title="@GenAI Project 1: Text Summarizer with Bart",
                    description="THIS APPLICATION WILL BE USED TO SUMMARIZE THE TEXT WITH BART")
demo.launch()
