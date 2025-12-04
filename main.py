from config import HF_API_KEY
import requests

url="https://router.huggingface.co/hf-inference/models/cardiffnlp/twitter-roberta-base-sentiment"
headers={"authorization":f"Bearer {HF_API_KEY}"}
label_map={
    "LABEL_0":"Negative",
    "LABEL_1":"Neutral",
    "LABEL_2":"Positve"
}
def analyse_s(text):
    try:
        response=requests.post(url,headers=headers,json={"inputs":text})
        if response.status_code!=200:
            return{"error":f"API error {response.status_code}:{response.text}"}
        result=response.json()
        preds=result[0]
        sorted_r=sorted(preds,key=lambda x: x['score'],reverse=True)
        top_label=sorted_r[0]['label']
        top_score=sorted_r[0]['score']
        all_scores={
            label_map.get(pred['label'],pred['label']):round(pred['score'],3)
            for pred in preds
        }
        return{
            "text":text,
            "sentiment":label_map.get(top_label,"Unknown"),
            "score":round(top_score,3),
            "all_score":all_scores
        }
    except Exception as e:
        return{"error":str(e)}
texts=input("ENTER FOOD REVIWES:")
result=analyse_s(texts)
print(result)

